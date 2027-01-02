# Changelog

Releases after 0.6.5 are on [GitHub](https://github.com/amasat01/hawk/releases): the notes are the pull request body.

## 0.8.0 (unreleased)

### Breaking

- **Each target of a build is lowered from the same request.** No target leads or follows another, so a row of `hawk.targets.TARGETS` states `about`, `entry` and `format` and no `cut`. In a description built for several targets, a member a target's `plan` states as `null` is one that target's own description does not hold: its view (what it loads, binds and describes) has no such key and equals the description of that target built alone.
- **A JAX function runs on whichever device its arrays are on.** Its first lowering prepares the kernel for every device `jax.devices()` lists for the platform, so one jitted function serves every card and JAX's default device no longer decides where it runs. A module exported (`jax.export`) by an earlier release is exported again: `hawk.frameworks.jax.preload` refuses its recipe files by name.
- **A work folder holds many builds, each in its own folder under it.** `hawk.artifact.build(kernel, folder)` and `hawk.build(kernels, folder)` put each build under `<folder>/builds/<key>/`; open the built files through `Artifact.library` and `.place`, never by name under the work folder. `Artifact.directory` and `Bundle.directory` are the folder you passed. A folder written by 0.7 is not read: build again. Loading a name the folder never built raises `HawkError` listing the built names.
- **`Artifact.entries` and `hawk.artifact.Entry` are removed.** Whether the store answered a build is `Artifact.hit` and `Bundle.hit`, the compile time per target `Artifact.seconds`, the compiler's warnings `Artifact.complaint`, and what a build made of a unit for each target is `Artifact.description['targets'][target]`. Both old names are refused with that sentence.
- **The kernel keyword `group=` is now `compact_by=`.** `@hawk.kernel(compact_by=32)` or `@hawk.kernel(compact_by="sample")` states the sample count in which finished samples are compacted away, and the kernel's attribute of that name is `compact_by` too; `group=` is refused as an unknown keyword. `hawk.group` is unchanged.
- **A sample is your data, a lane is where it runs.** `Kernel.lane_space` is `Kernel.sample_space`, and `hawk.ext.Kind(..., lanes=IndexSet())` is `Kind(..., samples=IndexSet())`: the set lists samples, and launch lane `t` runs sample `map[t]`. The old spellings are refused by name. `hawk.group(lanes=N)` keeps its word: a group is N lanes of a launch.
- **A group sums in sample order with `order="sample"`.** `g.sum(v, order="lane")` is refused by name, naming `"sample"`; C++ written for a backend says `aether::order::sample`, and the old tag `aether::order::lane` is a compile error naming the new one. `hawk.artifact.describe` states the elements of one slice of a team array as `team_planes.<name>.size`: a script that reads `per_lane` gets a `KeyError`. `hawk.raise_kernel` holds a raised kernel's launch axes as the `Grid` argument `sample` and refuses a raised kernel that also has an array named `sample`.
- **Messages say sample for one of the independent inputs.** The refusals about a Grid read (`sample.<label>`, `sample[k]`, `near()`), a rank-0 value, `where=`, `when=`, a by-key store under `conflict='any'`, an update that returns its old value and a bound count say sample where they said lane; the Grid parameter of a kernel is conventionally named `sample`, and a script matching one of these sentences reads the new word. "Lane" stays for a group's lanes and for execution slots.
- **hawk is the only Python package.** The runtime (`eagle`), the numerics (`aether`) and the intermediate representation (`raptor`) are no longer Python packages and nothing imports them: hawk calls one compiled backend library per backend through a generated binding, and the libraries have no Python surface. Every call that was written after `import eagle` is a hawk call now, one name for each thing and no alias; the full table, old call to hawk call, is [the migration page](docs/content/migration.md).
- **The floors are Python 3.12, NumPy 2.2.5 and, for `hawk.frameworks.jax`, JAX 0.12.0.**
- **`hawk.artifact.reset()` empties the stored files and leaves the cache counters.** `cache_stats()` counts since the process started; to measure one stretch of work, subtract two readings.
- **hawk checks the installed backend binding against the range its own metadata states**, on the binding's first use, and refuses a release outside it by name. `packaging` is a runtime dependency for this.
- **Dropped with no replacement:** performance warnings, clearing a bound plan (bind again), recording a launch under an active set, the MPI ranks and their collectives, the plugin registry (`hawk.artifact.plugins` is `hawk.load` and `hawk.deploy`), and the forced launch modes of the benchmark cards.
- **Nothing is launched while a stream capture is open.** Every hawk call that queues device work (an eager launch, a copy or other whole-array operation, a runner's run, a graph's `launch`) is refused by name while a capture of torch, CuPy or Warp is open, and a call given a stream that is being captured is no longer recorded into that capture. Write instead: capture your own work and add the graph with `g.add(subgraph=graph, reads=..., writes=...)`, or add `g.driver_graph()` to your own capture as a child graph. The `prepare` method of a torch or Warp bridge function is removed with it: they bound a plan ahead of a capture so a call inside it could run, and no call runs there now. Make the output arrays with an ordinary call, capture the other library's own work, and add the graph with `g.add(subgraph=captured, reads=..., writes=...)`; a name that is gone raises Python's own `AttributeError`.

- **Keyword renames.** `policy=` is gone from the kernel language. `hawk.sum`, `max`, `min`, `mean` and `hawk.scatter` take `contract=` (`contract="ordered"`, `"compensated"`, ...); a bit-mask scatter needs no keyword, `|=` alone states it. `dispatch(...)` and the per-group override of `vjp(...)` take `strategy=`. `build_policy=BuildPolicy(...)` is `settings=BuildSettings(...)`. The old spellings are refused; no alias is kept.
- **Kernels are now compiled by backend libraries, not by Python code in hawk.** One compiled library per backend lowers a kernel, finds its compiler, builds and caches the result; hawk asks it. `pip install raptor-hawk` pulls `raptor-backend` (the module hawk talks to them through) and `raptor-backend-cpu`; the `cuda12` and `cuda13` extras add `raptor-backend-cuda` and the NVIDIA packages of their CUDA major, and the `embedded-c` extra adds `raptor-backend-embedded-c`. The bare `cuda` extra is gone. `aether-dsc` and `raptor-core` are no longer dependencies, and `import aether`, `import eagle` and `import raptor` are not needed by hawk's build path.
- **Where hawk looks for a backend library.** In the folders that installed distributions declare under the entry-point group `hawk.backends` and in those of the environment variable `HAWK_BACKEND_PATH`. A folder whose manifest has a key other than `name`, `version` and `targets` (a `wings` key included), lacks a member, or states a target id that is not a lowercase identifier is refused with the reason, and the other folders still load; `hawk.backends.refused()` lists them. A target no library found serves is refused by name, with the refused folders.
- **Build options are declared by each library.** `options={"<target>.<key>": value}` reaches the library, which refuses a key it does not declare, naming the ones it does. The keywords `host_profile=`, `device_arch=` and `literal_table=` are removed: Python refuses each as an unexpected keyword argument. State the option instead: `host.profile`, `cuda.arch`, `cuda.literal_table`.
- **`stated.asked`** in a library's account of the machine (`hawk.targets.machine`) shows the level and the options as the build resolved them, so a default you state and a default you leave out are one build key.
- **`Kernel.walk` is hawk's own small record.** It no longer carries `arg_spec`, `finish` or `slot_types`: read the slot order from `Kernel.arg_spec`, and what a build states (slot types, the finish plane) from `hawk.artifact.describe` or the sidecar.
- **`hawk.passes.contraction` is removed.** Whether a sum of products runs as a matrix product is the library's decision; read the `contractions` member of `hawk.artifact.describe` or of the sidecar (`route`: `gemm` or `direct`, and the `products` with their shapes).
- **The `contraction` build setting is refused by name.** The library's device card chooses, per scalar type and architecture, between a matrix product and the kernel's own loop; no setting selects it.
- **The fold setting is `fold_rows` everywhere.** It was spelled `fold_k` in the request a build sends to a backend library and in a refusal that names it; the request key, the library's account of its settings and the refusal now say `fold_rows`, as `BuildSettings` does. There is no alias.
- **`HAWK_COMPILE_JOBS=0` means no cap** on compiles that run at once. It used to be refused.
- **The embedded C target is spelled `embedded-c`.** Write `targets=("embedded-c",)` and options `"embedded-c.<key>"`; its backend library comes with the `embedded-c` extra. The old word `c` is refused by name. The `embedded_profile=` keyword of the build calls is removed (Python refuses it as an unexpected keyword argument): pass the profile to `hawk.embedded.export(profile=)`.
- **`HAWK_AETHER_INCLUDE` and `HAWK_EAGLE_INCLUDE` apply only to building hawk from source.** They no longer change what a kernel compiles against: each library carries its own headers.
- **Target ids have one spelling.** An id a library states and a target name you pass (`targets=`, `hawk.targets.machine`, the prefix of an option such as `cuda.arch`) is lowercased with each run of whitespace, dashes and underscores written as one dash and none at either end, so `" CUDA "` is `cuda` and `"Embedded_C"` is `embedded-c`; the result must be a letter followed by letters, digits and dashes, or it is refused by name. Refusals and `hawk.backends` show a backend's name the same way (`embedded-c`). Two folders whose ids have the same spelling serve one target and stop the search with an error naming both, as two folders with the same id did.
- **The sidecar and `describe` member `digest` identifies the lowered unit.** It covers what a kind adds when the unit is lowered, so a kernel under an active-set kind and the same body under the default kind differ in it. It was the digest of the traced body in 0.7.x; that identity is now `Kernel.body_digest`.
- **The stamp file of a published unit is `.hawk_stamp`** (it was `.hawk_unit`); its members are unchanged. The sidecar has no `element_counts` member: `slot_shapes` states the same fact.
- **`hawk.run` and `hawk.load` run through the backend library's runtime.** The planes, the plan, the launch, the folds of compensated sums and of sums over samples, and the scratch planes between the stages of a split kernel are the library's; hawk's own launcher and its compiled helper no longer take part. `ArgBlock`, `descriptor_for_sidecar`, `kind_for`, `DEVICE_CPU` and and the loaded kernel's `rebind`, `descriptor`, `block`, `entry`, `library` and `folds` are removed (a bound plan's `rebind(**planes)` replaces planes between launches). Threads calling into one library's runtime take turns in the library; hawk keeps no lock of its own.
- **Inputs of `hawk.run` are arrays.** A NumPy array, or anything that exports DLPack, is bound (an array that is not a NumPy array is handed over as it is, whether or not it also exports a buffer, so one that needs a transpose or a reshape is refused by name); a plain buffer (`array.array`, `bytes`) is refused by name: wrap it in `numpy.asarray`.
- **A loaded kernel no longer has `bind_all` or `launch`.** Plan the kernel and bind it: `hawk.plan(kernel).bind(**planes)` returns a `BoundPlan`, `launch()` runs it, `rebind(**planes)` replaces planes between launches, and `hawk.run` stays the one-call form over the same checks.
- **A per-sample plane holds exactly `n_samples` samples.** A longer or a shorter plane is refused before the launch, naming the plane, its declared width, the shape it must have and the slice to pass (`x[:n]`). A prefix of a longer plane used to be run on.
- **The library owns a sum's compensation plane** (`<target>_c`, and a cell's rows): binding one is refused by name; the target alone holds the compensated sum after the run.
- **`base=` and `count=` mean what the library says for the kernel.** A thread-box kernel's range counts threads, and a kernel that reads an index set takes one range of positions; hawk no longer computes a thread count.
- **A kernel call runs through `hawk.deploy`.** `k(...)` is `hawk.deploy(k)(...)`, the plan kept on the kernel; hawk no longer imports `eagle` anywhere. `Kernel.broadcast_call` is removed: a plan classifies a broadcast shape itself. An argument a call refuses is a `HawkError` (it was a `ValueError` from eagle), and the gradient of a Python number given for a per-sample input is refused by name (pass a one-element array); an array that varies along no axis is bound as one cell of its own memory.
- **`hawk.primitive` is `hawk.function(jvp=, vjp=)`.** `hawk.primitive`, `hawk.ext.primitive`, `hawk.ext.primitives` and `hawk.ext.PrimitiveDef` are removed with no alias: `@hawk.function(name=..., jvp=..., vjp=...)` takes the same rules and is written once and called, not inlined. A function given one rule derives the other direction from its body, where a primitive refused it; a second body under a taken name is refused by the function table.
- **`HostKernel` is `LoadedKernel`**, the object `hawk.load` returns. There is no alias.

### Changed

- A kernel worked by a team per sample over host arrays now runs inside a graph of a device, in the form it was built for the host; a bundle built for the device alone is refused when bound over host arrays.
- Inside a device graph, `hawk.copy` to or from plain NumPy memory runs, staged through pinned memory the graph owns; a host step over such an array, and such a copy in a conditional arm or a loop body, still take `hawk.pinned` memory.
- **A bind that leaves out an output says a call makes it.** `plan.bind(...)` writes into your own arrays and refuses a missing output, now with "pass one (a call of the plan, plan(...), makes it for you)"; a direct call `plan(...)` is unchanged and makes an output it is not given.
- **hawk works on your device arrays on the card that holds them, whatever card is current.** Every read hawk makes of your array (its layout, a bind or rebind, a graph built over it, ordering a launch behind the library that wrote it) and adding a stepping kernel's `finished_count` and branch counters run with that card current, and your current card is current again afterwards; when that card is current already, nothing is changed. A call on torch tensors of one card while another card is current runs instead of being refused by torch, and a stepping kernel's counters no longer fault.
- **`hawk.frameworks.cupy.user_stream` runs a stream on its own card and reads that card when the handle is given.** The card comes from the driver each time you pass a handle, and the block runs with that card current, whatever card you have current; your card is current again after it. So the handle must be a live stream when you pass it: a freed or made-up handle used to fail at its first use inside the block, and now fails when it is passed. The words 0, 1 and 2 are the default streams of the card current when you pass them.
- **`hawk.load(..., sidecar=)` refuses the document of a build of the 0.7 line by name.** A dict that states `schema_version` and has no `loads` member used to fail with a `KeyError`; it now raises `HawkError` naming `sidecar=` and saying to build the unit again with this release.
- **hawk keeps your CUDA stream capture whole.** Inside a block where you capture a stream into a graph (CuPy's `begin_capture`), a bind or a plan call over your device arrays no longer ends your capture: hawk hands your memory over without ordering it against a stream the capture holds, and reading an array's shape and dtype orders nothing. A launch with the captured stream in scope (`with hawk.Stream(s): bound.launch()`) is recorded into your graph; a launch that needs the default stream while a capture blocks it is refused by name, and so is a launch over another library's arrays from a third stream while a capture blocks the default one (run it with the captured stream in scope, or end the capture first). The limit: when you capture a stream that does not block the default one, hawk cannot see the capture, so hand your arrays to hawk (bind them) before the capture begins. And a launch recorded into your capture waits for nothing outside it: work another library still has pending on your arrays on another stream must be finished before the capture begins.
- **Two threads may read a bound plan at once.** A thread that read `bound.arrays` (or another of the plan's reads) while a second thread was reading it for the first time could get `AttributeError: 'BoundPlan' object has no attribute 'arrays'` on a free-threaded Python; it now waits and gets the arrays.
- **`hawk.reverse` of a graph over torch tensors or Warp arrays on a card gives their gradients.** It read the array library's own dtype object and failed with "the dtype 'torch.float64' has no DLPack form"; it now reads the dtype the array's DLPack states.
- **`hawk.ActiveSet(mask).arrays(plan)` takes a mask on a card.** The two arrays it makes are in the mask's memory and of its library, so they bind beside your other card arrays; a CuPy mask used to be refused, and the arrays were always NumPy's.
- **A rebuilt kernel loads its new build and its older build stays in the work folder;** delete the folder to reclaim its space. Kernel names that differ only in case no longer overwrite each other.
- **A graph whose host table or driver graph you still hold does not close.** `graph.close()`, and leaving its `with` block, is refused by name while a `host_table()` or `driver_graph()` you took from it is alive, a stale table included, since another runtime may still call into the graph's memory through it; drop it and the close goes through. If the `with` block raised, that error is the refusal's cause.
- **Every exception hawk raises is a `HawkError`, and its name ends in `Error`:** `SettingError`, `BufferRequirementError`, `ShapeError`, `ToolchainAbsentError`, and `FloatModeError`, which the jax, torch and warp bridges raise for a plane that is not float32 or float64 or a call with no floating plane (it is also a `TypeError` and a `ValueError`).
- A `finished_count` or `<group>_mix` array bound to `hawk.run` is filled after the launch from the library's counters; a read-only one or one of the wrong length is refused by name before it. A launch of an automatic-step kernel takes one step unless `fused_steps` is bound.
- A segmented dispatch group runs from one launch of any of its branch units: the library plans the group, and the class, offsets and stale planes are its own (they are not bound).
- A strided array bound to a `hawk.host_step` is refused when the step is called, naming the step and the argument, as a kernel's strided argument is: pass a contiguous copy.
- A read-only array is accepted for an input of `hawk.run` (the kernel never writes it); a read-only array bound to a written plane is still refused by name.
- The sidecar of a split kernel states `source` (the name, digest and slot names of the unit that lists its stages) and every sidecar states `slots`, the unit's slot table in the order a run binds by.
- A host table runs a sample range again: the backend decides it from each launch's compiled unit.

### Added

- **`g.add(subgraph=...)`** runs a graph where it stands: a built `hawk.Graph` (its steps, as `g.add(graph)` does) or a CUDA graph another library captured (`wp.Graph`, `torch.cuda.CUDAGraph(keep_graph=True)`) as one node inside hawk's graph, with `reads=`, `writes=` and an optional captured reverse `vjp=` with `value=`, `cotangent=`, `gradient=`; `grad=False` holds a captured graph constant in a reverse. The same call works on a graph, a branch and inside a builder; it replaces 0.7's `eagle.child(owner, reads=, writes=, name=)`.
- **`Bundle.place`, `Artifact.place`, `.hit`, `.seconds` and `.complaint`.** `place` is the build's own folder, where its library and files are; `hit` is `True` when the call compiled nothing (the store answered every unit, or the folder already held the build). `Artifact.seconds` is `{target: seconds}` the compile of the unit took and `Artifact.complaint` `{target: text}` what the compiler warned (empty when nothing); `Bundle.seconds` and `Bundle.complaint` hold them by unit name. A build answered from its place states the facts of the build that made it.
- **The backend library and `hawk.backends`.** `hawk.backends.found()`, `serving()` and `refused()` say which libraries hawk found and what each serves; a backend is named everywhere you read it (the keys of `found()`, a backend's `name`, a bound plan's and a graph's `backend`) by the word you install it by: `cpu`, `cuda`, `embedded-c`. `hawk.targets.machine(target)` is what a library says about its machine.
- **Mixed graphs.** A graph holds host work, pinned memory and device memory together: host steps join a device graph, and `copy` runs on the device door. `hawk.GraphComposer` builds graphs under a routing and keeps a fired history; `Graph.arrays()` and `Graph.node_kinds()` list the arrays a built graph carries and the kind of each node; `Graph.plot(ax)` draws it with matplotlib; a runner is a step of a graph (`g.add(runner)`), reversible with the graph.
- **Array makers.** `hawk.zeros`, `hawk.empty` and `hawk.pinned(shape, dtype, device=)`, and `hawk.import_buffer(obj, requirements)` with `hawk.Requirements` and `hawk.BufferRequirementError` for an array another library owns.
- **Plans.** `Plan.on(structure)` forces the structure of a deployed plan; `bind(capacity=)` and `BoundPlan.set_count` give a prefix sample set; `BoundPlan.partitions` and `BoundPlan.entry_reports()` state what the plan was given and what the library reports for its device function.
- **Reads and a block on a bound plan.** `BoundPlan.tile_count()` reads the tiles a host launch will run, `device_capacity()` the `(resident, wave)` of a device plan (a host plan is refused by name), and `launch(block=N)` runs a device launch with `N` threads per block (a host launch is refused by name). A map made by hand binds to a launch as `active_map` and `active_count`. See the pages on [a hand-made map](docs/content/howto_hand_made_map.md), [a busy plan](docs/content/howto_busy.md), [the build cache](docs/content/howto_build_cache.md) and [the host compiler](docs/content/howto_host_compiler.md).
- **Runners.** `hawk.simulate(..., history=True)` (or an integer, every k-th step) keeps the state; `events="refine"`, `on_no_event=`, `Runner.t_stop` and `Runner.event_status` run refined events on units built with `hawk.deploy(..., refine=)`; `Runner.figures()` and `Runner.pipeline` read what the run chose; `RunReport` carries `build_s`, `slot_fill` and `mode`.
- **Whole-plane calls.** `hawk.fft.c2c`, `r2c` and `c2r` and `hawk.matmul` are whole-plane calls like `hawk.reduce` and `hawk.copy`.
- **A JAX floor.** `hawk.frameworks.jax` needs jax 0.12.0 or newer, the oldest with both the foreign-call interface the compiled launch handler is built against and a versioned array hand-over, which states that a JAX array is read-only; an older jax is refused by name with the floor in the message. `pip install raptor-hawk[jax]` installs it.
- **Groups of lanes.** `with hawk.group(lanes=8) as g:` (or `over=("col",)`, the lanes along named `Grid` axes, or `key=k, keys=K, max_size=N`, the lanes with an equal key, every key in `[0, K)`) states a set of lanes that cooperate. Inside the scope `g.rank` and `g.size` are values, `t = g.scratch("t", Scalar)` declares scratch read and written by place (`t[g.rank] = v`, `t[g.rank]`, `t.at(g.rank + 1, edge="wrap")`), `g.barrier()` separates two phases, and `g.sum(v, order="tree" | "sample" | "any")`, `g.min`, `g.max`, `g.any` and `g.all` combine one value per lane. Outputs assigned in the scope belong to the group. Building the IR is all this does for now: a kernel with a group is refused by name when it is built for a target. A kernel holds one group, at the top level of its body, without `if` or `for` inside it.
- **Neighbour reads on a `Grid`.** `u.at(row=r, col=c, edge="clamp" | "wrap" | "zero")` reads a per-sample input at another lane with one index per sample axis, and `u.near(col=1)` is the short form (this lane's coordinates moved by integer offsets; `edge=` as in `at`). A coordinate outside its axis now follows the edge rule; it used to read the first value of the next row, and only the very last lane was held. An input read this way is bound as a plane that states the `Grid`'s axes (the array may still be given flat).
- **Winners of a minimum or maximum.** `hawk.scatter(y, contract="ordered")[k].min(v)` (and `.max(v)`) leaves `y` as the unordered fold does and also records which lane gave each element: `BoundPlan.winner("y")` returns the winner plane as the run wrote it (`<y>_winner`: `uint32`, or `uint64` in a kernel stating `index_width=64`, of the plane's shape) holding the lowest sample whose value equals the element's finished value, and every bit set for an element no lane reached or that holds a NaN: that value is `hawk.no_winner(dtype)`. Migration: replace `w == -1` with `w == hawk.no_winner(w.dtype)` and `w >= 0` with `w != hawk.no_winner(w.dtype)`. The run makes the winner plane, every bit set, when you leave it out, or fills the one you bind. A team run gives the winners of a one-thread run. A vector or matrix value under `contract="ordered"` is refused by name. `jvp` and `vjp` of such a kernel work through the winners: the tangent of an element is its winning sample's tangent (an element no lane won keeps its incoming tangent), and a lane's value takes the element's adjoint only if it won. Bind the primal run's `plan.winner("y")` to the derivative under the winner plane's name (`y_winner`). Without `contract="ordered"` the derivative of `.min` and `.max` is refused by name.
- **`hawk.append`.** `slot = hawk.append(out, value=v, when=cond)` adds the value of every lane whose condition holds to a list (a plane declared with one axis, its capacity), in no promised order, and returns the lane's place (`-1` when its condition is false). A vector value is stored whole. A one-element integer plane made with the run counts the lanes that asked: `BoundPlan.count("out")` reads it, and a run that asks for more than the capacity drops the extra values without an error. `jvp` stores the tangent at the place of its value. `vjp` reads the adjoint of the list at the place each lane took: store the slot in an integer plane of the kernel (`place = slot`) and bind it to the reverse kernel; a kernel that stores no slot is refused by name.
- **More updates by key.** `hawk.scatter(y)[key]` has the methods `.min(v)`, `.max(v)`, `.and_(bits)` and `.xor(bits)`: each folds every lane's value into the plane's own start value in any order, the result of `np.minimum.at`, `np.maximum.at`, `np.bitwise_and.at` and `np.bitwise_xor.at`. `hawk.scatter(y, conflict="any")[key] = v` lets lanes share a key: some lane's whole value wins. The methods `.exchange(v)`, `.compare_exchange(expected, v)` and `.add(v, old=True)` return the value the cell held, in the order the lanes arrived: the update runs once, where it stands, and later statements read what it returned. A vector value stored, minimised or maximised by key (`hawk.scatter(y)[i, k].min(v)`, `= v`) acts per component in a sink declared with named axes. A vector or matrix `+=` is one update too, adding each component at its own element (`plain`, `auto`, `compensated` and, for a vector, `ordered` contracts). No update beyond `+=` and `=` has a derivative: `vjp` and `jvp` refuse each by name.
- **Graph builder: `match` on a cell takes a `case _` default and integer labels in any order** (one SWITCH for the cases 0, 1, 2, ... with no default, else a chain of conditionals that each compare the cell with a one-element plane holding the label). **`Graph.update(a=0.3)`** (or `{"<launch label>.a": 0.3}`) changes a value a launch binds by value, between replays, with no new record; a graph made with `record=True` refuses it by name.
- **Small queries over the library.** `hawk.device_props("<target>:<ordinal>")` returns a read-only mapping of exactly the members the device library states (name, memory and clock figures, peak bytes and flops, `fp64_ratio`, both ridge points), read as `props["sm_count"]`; `hawk.host_threads()` and `hawk.set_host_threads(n or None)` read and set the host thread count; a bound plan has `names` and `n`; `hawk.to_numpy` takes one array or a whole result (a plan's run, a simulation) and converts every array in it.
- **`hawk.host_step`** records a Python function in a graph beside kernel launches: `Mutable` marks the arguments it may write (the rest arrive read-only), it may return the values of its `Mutable` arguments, `@<step>.reverse` gives it a gradient through `hawk.reverse`, and `Graph.add(step(x=a, y=b))` or the same call inside `@hawk.Graph.builder` records it. See "Your own Python step, and how to give it a gradient".
- **A plan from `hawk.deploy` takes a read-only per-sample input of a `Grid` kernel broadcast in `bind`, `run` and a call**, and `rebind` keeps its kind: any shape of it, or the compact buffer it holds, is taken, another kind is refused by name. The first bind of a new shape builds that shape's kernel once (cached on disk, with the options of the deploy). A plan made from a loaded artifact refuses a broadcast shape by name.
- **`Plan.bound(planes, ...)`** is the one function every run form binds through (a call, `Plan.run`, `Plan.bind`, `hawk.run`, a runner).
- **`hawk.plan(loaded, structure=hawk.HostTeam, *, npartitions=None, partitions=None)`** plans a loaded kernel (`hawk.load`) under `hawk.HostTeam` or `hawk.HostSerial`; `npartitions=k` splits the range evenly and `partitions=[hawk.Partition(base, count, n), ...]` states the partitions, `hawk.Partition.whole(n)` being the whole range. `hawk.DeviceKernel` names the device structure: a plan under it runs on arrays in device memory.
- **`Plan.bind(**planes)`** checks the planes exactly as `hawk.run` does and returns a `BoundPlan`: `launch()` runs it and returns the host tiles the library ran, `rebind(**planes)` replaces the named planes, `planes` lists what is bound, `counters()` reads the library's counters and `close()` frees its handles. **`Plan.run(**planes, returns=None)`** binds, launches once and returns the output plane, or a dict by name for several; an output left out is made, and `returns="numpy"` hands NumPy arrays back.
- **`hawk.deploy(kernel or [kernels], *, targets=None, scalar_type="float64", cache_dir=None, contraction=None)`** builds one kernel, or a list as one bundle, and returns a plan, or a tuple of plans in order. `targets=None` builds every target whose backend library says it runs on this machine; a stated target that does not run here is refused with the library's own reason.
- **A plan runs where its arrays live.** Arrays cross by DLPack, host or device memory: a plan over arrays in host memory runs on the host library's door, one over arrays in device memory (CuPy, torch, anything that exports DLPack) on the device library's door for that device, made on first use, one stream for each device. Arrays in two places in one launch, or in one graph, are refused by name. An output left out is made by that door and handed back by the same protocol: a NumPy array for host inputs, an array of the library the inputs come from for device inputs. A launch over device memory is queued: `BoundPlan.launch()` and `Graph.launch()` return at once, `hawk.synchronize()` waits on every open door, and the one-call forms (`k(...)`, `plan(...)`, `Plan.run`, `hawk.run`, `g(n)`) wait before they return. `hawk.to_numpy` copies a device array into host memory and `hawk.asarray(x, device="<target>:<ordinal>")` copies an array onto a device, both through the library's door; no "not in this build" refusal remains. `hawk.targets.runs_here(target)` states whether a target's library runs on this machine, and why not.
- **`hawk.reverse(record, cotangents, wrt=None, strict=False, policy="compensated")` returns `hawk.runner.Gradients`**, a read-only mapping by plane name whose `report` (`hawk.runner.GradientReport`) states, for each gradient, whether it is bit-reproducible (`report.bitwise`; `False` for one fed by a cross-sample scatter-add) and the passes over the memory the library made (`report.chunks`). `strict=True` refuses such a gradient with the library's reason and returns nothing. The library sums over samples in one deterministic compensated order: `policy="compensated"` and `"auto"` ask for it, `"ordered"` and any other word are refused by name. The sidecar states the named axes of a plane that the library states in a unit's launch record, in the form of a declared sink's axes.
- **Recorded runs and their reverse.** `hawk.deploy(kernel, record=True, window=16)` builds a kernel with the taping twin that keeps `window` steps and the vjp of its step (and of its `K` steps for a kernel taking a fixed `K`) in one library, and the sidecar's `derived` lists them (`role`, `kernel`, `digest`). `hawk.until_done` and `hawk.simulate` take `record=True`, `window=`, `memory_budget=` and `steps_reverse=` (`"per_step"`, `"fused"`, `"auto"`), and `hawk.reverse(run.record, {"x": cotangent})` returns the gradients by plane name, per sample for a per-sample plane and a 0-d sum for a shared parameter. A kernel with `time_step=` is recorded too (the start copy of its time plane is in the twin); `events="refine"` is refused by name.
- **A JAX function as a graph step.** `hawk.frameworks.jax.node(fn, reads={...}, writes={...}, name=None)` makes a step `hawk.Graph.add` takes: `fn` gets the `reads` as JAX arrays and its results are copied into `writes`, in their place in the graph, on the host and on CuPy device arrays. It replaces `eagle.frameworks.jax.node`; unlike it, the host waits at the node until the copies are done.
- **Graphs written by a builder, and their reverse.** `@hawk.Graph.builder` runs a function once and records the kernel calls in it (a call returns its output arrays; `g.result` is what `g(n)` returns); `if`, `elif`, `else`, `while`, `for _ in range(cap)` with `if not c: break` and `match` on a one-element `int32` or `uint32` array become conditionals read at every replay. `with g.parallel() as p` and `with p.branch() as b` write a fork whose exit is the join, with `b.wait(array)` as the way out of a race the library refuses. `g.bind(**arrays)` swaps a builder's arrays with no new record. `hawk.deploy(kernel, reverse=True)` builds the kernel with its vjp in one library, and `hawk.reverse(graph.record, cotangents, wrt=None)` returns the gradients of a `Graph(record=True)` by plane name, through forks, conditionals and `while` loops. A built graph is drawn from what the library describes: `str(g)`, `g.show()`, `g.to_mermaid()`, `g.to_dot()`, `g.edges()`, `g.schedule()`, `g.node_labels()` and `g.num_nodes()`.
- **`hawk.asarray`, `hawk.to_numpy`, `hawk.synchronize`, `hawk.banded_pack` and `hawk.banded_unpack`** move host arrays in and out as NumPy arrays, wait for pending launches, and convert float64 values to and from the 8-byte banded cell.
- The sidecar and `describe` of a reverse derivative state `gradient_of` (every gradient plane and its input), and those of a step as a pure map and of its derivative state `next_of` (each next-value plane and the carried plane it continues); those of a forward derivative state `tangent_of` (each tangent plane and the plane it is the tangent of).
- The sidecar and `describe` of a reverse derivative state `cotangent_of`: each cotangent plane and the forward output it seeds. `adjoint_like` now comes from the names the transform gave, not from a prefix.
- `hawk.artifact.describe(kernels, ...)` answers, with no compiler run, the sidecar a build would write, including for each unit of a kernel that splits into several (`stages[i]["sidecar"]`), a dtype for every slot, `planes_written`, `slot_shapes` and the `group` and `wire` of each joined plane name.
- `hawk.targets.machine(target)` returns what the library says about the machine it builds on for that target.
- `hawk.backends.refused()` and `hawk.backends.forget()`.
- The sidecar states `contractions` (each dense contraction a unit is, with its products and the `route` the library chose) and, for a kernel with `time_step=`, `refine_planes`. `hawk.targets.machine("host")` states `exact`: whether the resolved profile gives bit-exact values.
- The sidecar of a host build states `index_bytes`, the width in bytes of the index type its unit was compiled with; `describe` states the library's default. It is the width the unit's own layout table exports.
- **The gradient of a `Param` through a recorded graph.** `hawk.reverse(record, seeds)` returns the gradient of every float value a launch takes by number as a 0-d array, under the value's name, summed over samples and over every launch that binds the name to that number; `wrt=["a"]` asks for it and `"<launch>.a"` for one launch. It was refused by name before.
- `Kernel.body_digest`: a read-only property, the digest of the traced body alone (no name, kind or guard).
- `hawk.runtime.check_scatter_status` and `hawk.diff.CELL_PLANE`.
- `hawk.diff.step_function(kernel)`: one step of a time-stepping kernel as a pure map, named `<kernel>_step`, which `jvp` and `vjp` differentiate.
- `table.sample(x)`, `table.sample(x, y)`, `table.sample(x, y, z)`: a read of a `Table` at real coordinates in index units, one per axis (`filter="linear"` or `"nearest"`, `edge="clamp"`, `"wrap"` or `"zero"`). A whole coordinate is exactly the stored element; the derivative of a linear sample is the weighted accumulate into the table and the slope between neighbours in each coordinate, and a nearest sample has no derivative in its coordinates.

### Removed

- **Breaking:** the `eagle`, `aether` and `raptor` Python packages as a user surface (`import eagle`, `eagle.simulate`, `eagle.plan`, `eagle.arrays`, `eagle.Graph`, ...): see [the migration page](docs/content/migration.md) for the hawk call of each.
- **Breaking:** `hawk.compile` and every submodule of it (the host and device compile drivers, the toolchain finder, the NVRTC path, the payload server, the compile cache, the miscompile witness). The compiler is found, run and cached by the backend library; there is no replacement in Python. `hawk.compile.CompileOptions` is gone with them: pass `opt_level=`, `defines=`, `cache_dir=` and `options=` to `hawk.build` or `hawk.build_bundle`. Extra compiler flags (`CompileOptions.extra`) have no replacement.
- **Breaking:** the Python wing folders: `hawk.emit`, `hawk.ir` (the IR is internal), `hawk.targets.cards` and `hawk.targets.features`. What they held lives in the libraries. `hawk.embedded` stays with `export`, `render`, `EmbeddedArtifact` and `EmbeddedSource`; its `check`, `finish_report`, `refuse_audit_hits` and `report_text` are gone, since the backend that serves `embedded-c` writes and checks the text.
- **Breaking:** the `cards=` argument of `build_spec`, with `build_spec`, `shipped_card` and the `spec=` argument of `build` and `emit_source`. The numbers a build decides on are the library's; no replacement.
- **Breaking:** the box switch, `HAWK_BOX=0` (it built device kernels without a thread box). The device card of the library chooses; no replacement.
- **Breaking:** the zig fallback for a host compiler through the `ziglang` pip wheel. A host compiler is `$HAWK_CXX`, else `$CXX`, else `g++` on `PATH`; with none of them the build is refused with a sentence that names these three.
- **Breaking:** the ambient `with policy.using(...)` and `policy.fold_rows(k)` blocks. Build settings are one explicit value, `hawk.build_settings.BuildSettings(emit_form=, linalg_form=, wide_form=, launch_bounds=, fold_rows=, fast_entries=)`, passed as `settings=` to `build`, `emit_source` and `build_bundle`; a key that no target of the build declares in its manifest is refused by name.
- **`wide_form="team"` is refused by the library that cannot build it.** Beside a host target the device library builds the warp per lane and the host library refuses it from its own card, which builds `"auto"` and `"thread"`; a host-only build is refused from the host library's card.

## 0.7.11 (2026-12-04)

### Fixed

- With the published wheels and no source checkout, a banded `hawk.sum`, `hawk.max` or `hawk.min` over the samples failed to compile for the device (`eagle/cuda/WarpShuffle.h: No such file or directory`). `aether-dsc` 0.7.6 ships the header; hawk now requires it.

### Known issues

- A program compiled against the host table header of eagle 0.7.11 that calls its range entries must run with eagle 0.7.11 or newer; an older eagle crashes instead of refusing. 0.8.0 removes this by design.

## 0.7.10 (2026-12-01)

### Fixed

- A damaged file in the compile cache (truncated, emptied or overwritten) was served as a hit on every later build, so the same load error came back until the entry was deleted by hand. The cache now records each compiled file's digest and rebuilds an entry that no longer matches. Entries written by earlier releases carry no digest and are built once more.

## 0.7.8 (2026-11-17)

### Fixed

- A kernel built in stages (a wide value in the warp form, a reduction over samples that a later part reads, a long chain cut in parts), taken from `hawk.artifact.plugins(bundle)` and run through `eagle.plan.auto` or `eagle.plan.plan`, ran its first stage alone and returned wrong values with no error: on a GPU, a wide value in the warp form wrote 16 of 2048 samples. Each plugin now carries its kernel's `sidecar` and the plugins of its bundle (`bundle_plugins`), and eagle 0.7.8 attaches the stages from them. Upgrade both: with an earlier eagle the stages are still not attached. `eagle.deploy` and `eagle.plan.auto(kernel)`, which build their own bundle, were not affected.

## 0.7.7 (2026-11-14)

### Fixed

- `hawk.sum` and `hawk.mean` with `policy="ordered"` over sample axes that are not the trailing ones returned wrong values; that call is now refused by name when the kernel is traced. The ordered sum over the trailing axes or over every axis, and the `auto` and `compensated` policies over any axes, are unchanged.

## 0.7.6 (2026-11-10)

0.7.5 was tagged but never reached PyPI: 0.7.6 is the release of everything in 0.7.5 below, with one fix to how it is published.

### Fixed

- **A kernel after a host step on a device reads what the step wrote.** Work the step queued with its array library, forward or reverse, is now ordered before what follows in the graph; the host does not wait for it.
- The release no longer waits for packages that only an optional extra needs. hawk's `test` extra and eagle's `torch` and `jax` extras name each other, so each release waited for the other and neither was published.

## 0.7.5 (2026-11-10)

This section covers what changes from 0.7.4. New in this release: `hawk.chain` joins kernels into one, a banded scalar mode for GPUs with weak or no FP64, and cheaper runtime-index reads.

### Changed

**AVX2 hosts: host kernels now vectorise.** Results change in the last bits and match AVX-512.

**Arm hosts compile with fused multiply-add by default.** `native-vector-math` is now the default host profile on arm64, with any host compiler: results change in the last bits. `host_profile="native"` keeps the exact build.

**`Table.at` clamps every index to the table.** An index outside the table reads the nearest end element instead of whatever memory lay beyond it; an index already inside reads the same value, and a literal index a static extent bounds is not clamped. The clamp is one unsigned compare, so an in-range read pays one predictable branch. No migration is needed unless a kernel relied on reading past the end.

### Added

**`hawk.chain`: kernels in sequence, built as one.** `hawk.chain(predict, correct, finish, name="step")` saves the launches and the plane traffic between members. A member reads an earlier member's value by name; the build cuts the chain where one body would spill registers, from a per-device row (`fusion.json`), and a cut is an ordinary launch with the crossing values in planes the runtime makes. `hawk.diff.jvp` and `vjp` of a chain are chains of the members' derivatives. See the composition guide.

**Banded scalar mode.** `mode="banded"` builds a kernel whose real values carry about double precision on a GPU with weak or no FP64. Pack float64 planes with `eagle.banded_pack` and read results back with `eagle.banded_unpack`. Sums run through aether's compensated accumulator and give the same bits on every run; host and GPU results agree bit for bit. A build with a CPU target is refused, and so are the functions whose banded versions have not landed (`erf`, `erfc`, `rint`, `remainder`, `fdim`, `isnan`/`isinf`/`isfinite` inside a kernel, the random draws) and `hawk.scatter(..., policy="plain")`. See the banded section of the compiling guide.

**A Best practices page:** `Table` and `.at()`, both sides of an `if` run, wide values, `hawk.chain`, precompiling with the build's targets, letting hawk pick the host compiler.

**Masked vector variants on a GCC that carries the backport.** On GCC 13.0-13.3 and 14.0-14.2 under `native-vector-math`, hawk runs a witness of aether's masked-call miscompile once per compiler and CPU (verdict kept in the compile cache directory) and adds `-DAETHER_HVM_MASKED=1` when the compiler runs it correctly; your own `-DAETHER_HVM_MASKED` skips the check.

**A `Vector` component reads at an index computed with `m.int32`.**

### Performance

- A runtime-index read of a held `Item` is read in place; of an element-wise value, only that one element is computed; of a mutable plane with no store before it, read in place.
- Table reads at one runtime base and static offsets share one range test.
- Host kernels vectorise their lane loop under GCC before 14 too, and host code is built with `-fno-math-errno`, so a `sqrt` is one instruction and no longer keeps a loop scalar. Math functions no longer set `errno`.
- Reused vector temporaries are `Item`s and outputs are stored at their producer, so fewer copies are made.
- Host kernels no longer hold a vector lane for a finished sample, on every host: finished samples leave the tile between launches, and a lane whose sample finishes takes the tile's next live sample between trips. Runs whose samples finish at different times gain most; results are unchanged.
- Arm hosts: the trip loop runs four interleaved vector bodies under clang, lanes start farthest from their exit first, and macOS takes the cache sizes from `sysctl`.
- Arm hosts with GCC: `pow` runs inside the vectorised loop through aether's vector variant, and the host flags add `-fno-thread-jumps`, which keeps GCC from copying the call onto paths it cannot vectorise.

### Fixed

- A runtime read of an accumulated plane renders the chain it reads.
- A loop kernel traces on a FIPS-mode Python: loop bodies are keyed with sha256.
- A compile failure names a missing compiler, and the address-cap text appears only for allocation failures; a compiler killed by a signal under the cap names the cap.
- A pip-only nvcc compile keys the served headers by digest, so a fresh process hits the cache.
- CI takes the release version from the top heading of `CHANGELOG.md`, and a test stuck for ten minutes prints its stacks.

## 0.7.4 (2026-11-06)

A patch on 0.7.3: three code-generation fixes found by an application, and a change to how conditions combine.

### Fixed

**A wide value placed in its plane reads as an aether expression on the host loop interchange.** A product, sum, function, dot or cross over a placed value no longer fails to compile (`no member named 'cwiseMul'`); the lane proxy is a real expression view of its row.

**A long dependent chain no longer overflows the recursion limit.** A kernel that writes a wide Mutable from a chain of a thousand or more ops builds for a CUDA target: warp slicing and the element-by-element writer walk the chain with an explicit stack.

### Changed

**Breaking: arithmetic on a bool is refused, and conditions combine with `& | ^ ~` and `and or not`.** `(a < b) * (c < d)`, `+`, unary `-`, `abs`, `min`/`max` and the `hawk.math` numeric functions on a bool raise a `HawkError` at trace time (the C++ of a bool `*` was an int, which a derivative's bool lane row refused to compile). Migration: write `(a < b) & (c < d)`, or `m.select(cond, x, 0.0)` for a number. `and`, `or` and `not` on traced conditions are accepted in a kernel body.

## 0.7.3 (2026-11-05)

This section covers what changes from 0.7.2. Names that left are in the table at the end.

### Added

**`hawk.diff.with_derivative`.** One kernel that computes a kernel's outputs and their forward derivatives in one launch, usable as an `eagle.Graph` builder step.

**Wide per-sample values compile spill-free.** Plain per-sample code with wide values (a `Vector[512]`, a 24 by 512 table product, a masked dot product) no longer reserves a large frame of per-thread local memory. hawk picks the form per kernel and device: one thread per sample, a warp per sample with the value sliced across the lanes, or wide outputs staged through a block that serves several lanes and stored coalesced into the unchanged planes. Plain, stepped, derivative, grouped and segmented kernels are covered, and the switch points are per-device rows in `wide.json`; a sweep measures the forms and writes candidate rows for a new device. Results agree with the one-thread form to the ULP contract. `wide_form="auto"` (the default, for bundles that target a device), `"team"` (a warp per lane for wide accumulations) and `"thread"` are build options. Dot and norm over the lanes, and writes at run-time indices, are available when you ask for the warp form. See the new wide-values page.

**Faster whole-plane sums.** `t = hawk.sum(x)` into a `Mutable` folds several rows of 32 samples per warp in one batched fold (4 rows at one column, fewer as the width grows, chosen from the register residency line) and combines partials with a Fast2Sum on the device. The rows and the cell are bit-identical to before; a 16.7M float64 sum on a Quadro P2000 takes 6.1 ms, from 26.1. A compensated sum over a sample axis whose extent is a multiple of 1024 (`hawk.sum(x, over="sample")`) folds the warps of a full block in shared memory and commits once per block, within the compensated bound; every compensated sum now uses aether's one two-sum residual (`NaN` for a non-finite sum, `+0` for a zero residual).

**Fused `steps=K` kernels with derivatives.** `step_vjp(hawk.steps(k, K), steps_reverse="fused")` reverses all `K` steps in one launch, host and device, and `jvp` of a `hawk.steps(k, K)` kernel is `hawk.steps(step_jvp(k), K)`. `steps_reverse="auto"` picks per-step or fused from a measured table; see the derivatives page.

**`hawk.Meta`.** `Annotated[Vector[3], hawk.Meta(unit="km")]` attaches notes (JSON values) to a plane. hawk never reads them; they are written to the sidecar as `plane_meta` and come back by plane name from the kernel loaded through eagle. It works before Python 3.11.

**`launch_bounds=(threads, blocks_per_sm)`.** A build option and a `policy.using` keyword that compile a kernel with `__launch_bounds__`, so it fits an occupancy step; the sidecar records `launch.block`. Values do not change. `policy.using` also takes `contraction="direct"|"gemm"` for eagle's opt-in matrix-multiply route.

**`hawk.artifact.emit_source`.** Emits a kernel's CUDA and host text and its sidecar without compiling or writing, the same text `build` publishes, lane-set kernels included.

**`m.where` with an integer literal.** `m.where(i == 0, 3, i - 1)` on an integer index types the literal as the other branch, as `i + 1` does; a float against an integer value is still refused, now with the cast to write.

**`Staged[Vector[W], m.n_samples]`.** A staged buffer counted by the launch is one build for every launch size, where an int count is a build per size. The contraction record names its stride `"n_samples"`. An int count still works, and a count below the launch is a staging window.

**Wider contraction recognition.** A contraction written with component reads, several outputs or chained products is recognised.

**`Param` broadcasts.** One `Param` value is shared by all lanes, and `bind` refuses an index column of the wrong width.

**Derivative loops keep invariant reads out of the loop.** A table read at a compile-time or warp-lane index inside a guarded arm now leaves the loop with its invariant subtree, so `jvp` of a `hawk.steps(k, K)` kernel with a wide table product costs about 3x the primal, not 19x. Values are bit-identical. `steps_reverse="auto"` rows now carry a batch range and cover the wide matvec on the host and on the device class.

**Compile.** NVRTC builds lane reductions and reports the ptxas figures, there is a cross-process compile index and a compile card, and a machine with `cuda-bindings` but no NVIDIA driver reports no device instead of failing every build.

**Host loops.** Kernels that read lookup planes keep wide carries in rows of the tile, and `vectorise_blocker` says why a loop was not vectorised.

**New how-to pages.** Wide values, casting rays against shapes and meshes, and drawing random numbers in a kernel.

### Changed

**Host kernels on the default profile now vectorise.** A float select on the host is a bitwise blend, not a `?:`, so GCC vectorises the trip loop of an ensemble kernel (the performance card's host arm runs about 4x faster at 1e5 samples); aether's `sqrt` is inline. Results move within the FMA-contraction band (states about 1e-12 after 1e2 to 1e3 steps; the card's max error over its bound is unchanged at 6.4e-3); the exact profiles `native` and `portable` are bit-identical to before, and the device text is unchanged.

**`host_profile="native-vector-math-nofma"`.** The default profile's vector code with `-ffp-contract=off`: a kernel's vector and per-sample builds agree bit for bit, for about 25 % less speed. The default stays `native-vector-math`.

- The autodiff-against-torch card moved into eagle's feature card; the autodiff example points at its `vjp_vs_torch` row.
- Kernels that already compiled without a spill build as before.
- A team-form matrix of 1024 or more elements reaches its scratch through a copy stage that launches a block per lane and copies with the block's threads, not one thread per lane: the 512 by 512 solve row is 1.5x faster on the P2000 and the copy is exact. A bundle's first stage of such a kernel now carries a `team` record.
- `policy="ordered"` is one fixed grouping that depends on the number of lanes only: the same bits on every launch, device and the host, whatever the team size. A plain ordered sum adds 65536 virtual lanes (lane `l` takes rows `l`, `l + 65536`, ...) folded by a halving tree, 1.2 s to 3.4 ms on a 16.7 M sum (as fast as `auto`); an ordered scatter keeps its per-cell order and runs 2.3x faster. The ordered totals change in the last bits against 0.7.2.
- macOS wheels need macOS 15 or newer. CPython 3.13t is dropped: nine wheels per platform, the install page names 3.14t and 3.15t.
- `make gate`, `make gate-gpu` and `make gate-all` are what CI runs; hawk tests with `nvcc` from `CUDACXX` or `CUDA_PATH`, NVRTC only when none is set; the CUDA toolchain in CI is NVIDIA's pinned 12.9 redist archives.

### Fixed

- A 0-d device array given for the plane a reverse sums into stays on its device; it raised a TypeError from NumPy.
- A Python float beside a `Grid` launched with one lane no longer fails with `float has no attribute reshape`.
- A `WideOut` stored only by key traces.
- A net-axis perturbation keeps untouched gradients within 2 ULP of their atomic commits.

### Removed

| Gone | Use instead |
|---|---|
| the hawk autodiff-against-torch card | the `vjp_vs_torch` row of eagle's feature card |

## 0.7.2 (2026-10-29)

This section covers what changes from 0.7.1. Names that left are in the table at the end. hawk now asks for `aether-dsc>=0.7.2`.

### Added

**Rays.** `hawk.math.ray_tri(o, d, a, b, c)`, `ray_aabb(o, d, lo, hi)` and `ray_sphere(o, d, c, r)` return a width-4 vector, `[hit, t, u, v]` for a triangle, `[hit, t_enter, t_exit, 0]` for a box and `[hit, t0, t1, 0]` for a sphere. `hit` is 0 or 1 with a zero derivative; the other entries differentiate (`vjp`, `jvp`), with no term for a ray that just grazes an edge. Parallel rays, zero-area triangles and zero direction components give finite values and finite gradients. They run on the host, CUDA and the C target. `hawk.geometry.build_bvh(triangles)` builds a bounding-volume tree on the host and `hawk.geometry.closest_hit(...)` walks it inside a kernel. A new domain page, [line of sight](docs/content/vocabulary/24_line_of_sight.ipynb), shows eclipse shadows from a mesh in single precision. This release checks correctness; speed numbers come later.

**Sample sets.** `Kind("screen", lanes=IndexSet())` runs the lanes in a map you bind (`active_map`, `active_count`): launch lane `t` runs lane `map[t]`. `hawk.sample_position()` is `t`. Keyed sums, `hawk.scatter`, `vjp` and `jvp` work under a map; a keyed sum is rounded in the order the lanes arrive, so it matches a dense launch to the ULP contract, not bit for bit. `IndexSet(width=64)` is for a dense extent past `2**31 - 1`; the bind refuses a map that is out of range or lists a lane twice, and names the first bad position. `IndexSet(prefix=True)` runs the first `count` lanes, with the count read from a one-element plane on every run, so one build serves any batch size up to its bound; sums, keyed sums and `vjp` cover the live lanes only and the rest are untouched.

**Run-time trip counts.** `for k in range(n, max=K)` runs `n` iterations, held to `[0, K]`, and is never unrolled. Without `max=`, `jvp` works and `vjp` is refused by name.

**Larger matrices.** `m.solve`, `m.lu`, `m.cholesky`, `m.eigh` and the others take matrices up to 4096 by 4096. Past 32 by 32 a team of threads works each lane's matrix in scratch eagle owns; below it the one-thread form is unchanged, bit for bit. `build_bundle(..., linalg_form=)` (the build option, not kernel code) overrides: `"auto"` (size decides), `"team"` (a team at every size) or `"thread"` (refuses above 32). `m.lstsq` with more than 32 unknowns uses Householder QR instead of the normal equations. A Gram product and `J^T r` summed over rows (`hawk.sum(hawk.outer(j, j), over=...)`) is recognised and built as one ordered block sum. A team operation inside a loop body or under a `launch.box` is refused by name.

**Ordered sums where they were refused.** `policy="ordered"` now works for a sum over a kept axis (`hawk.sum(x, over=...)`), for the gradient of such a sum, and for `hawk.scatter(sink, policy="ordered")` with a scalar or vector payload, in a `for` and with several statements per plane. A scatter adds each key's lanes in fixed chunks of sample order, with no atomics: the same lane count and target size give the same bits on every launch and thread count, and a different size differs from `np.add.at` only in the last bits.

**Shared helpers are plain functions.** A function you define yourself and call from a kernel with traced values gets the same control-flow treatment as the kernel body (`if`, `for`, `break`), once per function, and is inlined; derivatives go through its body. Library functions are never rewritten. `@hawk.primitive` is the top-level spelling of `hawk.ext.primitive` for a custom derivative rule: bare `@hawk.primitive` names it after the function, a primitive with no rules differentiates through its body, and running a notebook cell twice re-registers the same function without an error.

**Complex pairs.** `hawk.math.cmul`, `conj`, `abs2` and `arg` work on a `Vector[2]` of (re, im), with derivatives, beside `eagle.fft`.

**Local memory is checked.** A kernel whose per-thread local memory is past the device limit is refused at build by name, with the number and the way out. The sidecar records `launch.local_bytes`, `local_source` and `local_limit`, and the keyed record carries the payload shape.

### Changed

- `Index` planes bind as `int32`: the sidecar records `int32` and lists them in `index_planes`; an `int64` array whose values fit is converted, one that does not is refused by name. `Index[int64]` declares a 64-bit index plane. The C target takes an `Index` input as `int32_t*`.
- With `policy="ordered"`, the skip key of a scatter is `-1` only. Any other negative key, or a key past the end, is an error reported by name; before, any negative key added nothing.
- The host runtime refuses a plane name the kernel does not declare, as the device route always did. An example that over-binds now fails by name.
- Generated code for kernels that use none of the above is unchanged.

### Fixed

- A float32 kernel that reads a plane at a loop-invariant row from inside a branch re-read it on every trip of the loop (slower than 0.7.0). Those reads are hoisted again, and a read that may be out of range stays guarded.
- An ordered scatter with a key outside the target stays in bounds and says so by name, and its key log can no longer carry an aborted launch into the next run.

## 0.7.1

`hawk.math.pair_index()` gives a lane its pair `(i, j)`, `i < j`, for a launch over the N(N-1)/2 pairs of N items with no lane for `i >= j`: declare `Grid["pair"]`, pass `pair=N*(N-1)//2`, read items with `x.at(i)` / `x.at(j)`. Lane `k` is `k = j(j-1)/2 + i` (`j` slow, `i` fast), found from a float estimate corrected by one step each way, in 64-bit integers on the host, CUDA and C targets; it is exact for every `k < 2**31` in `float32` and every `k < 2**53` in `float64`. Per-pair outputs, a keyed `+=` row sum, an OR bit mask, `vjp` and `jvp` work on it as on any one-axis `Grid`.

`hawk.scatter(mask, policy="or")[word] |= bits` ORs a 32-bit value into a keyed `Int32` or `UInt32` plane: an N x N bit mask is one word per key and one bit per value. The commit is the target's atomic OR (`atomicOr` on the device, an `atomic_ref` under the host team, a serial `|=` in the C target), so any number of lanes may hit one word and the result is the exact `np.bitwise_or.at`, bit for bit on every target. There is no 64-bit integer plane, so a wider mask is two words per key. `|=` without `policy="or"`, `policy="or"` with `+=`, and a float plane are refused by name; `vjp` and `jvp` of a kernel that writes a bit mask are refused by name. A kernel that does not use it generates the same text as before.

Nested `for` differentiates, in `vjp` and `jvp` (and `jvp(vjp(...))`): reverse mode recomputes the inner loop inside each reversed outer iteration, its carried history in a local tape of the inner trip count; forward mode carries the inner tangents in the inner loop. An inner `break`, `jump=` through a nested loop and, in reverse, an inner loop that gathers a plane being differentiated are refused by name. The enclosing loop's index or carry can be read directly in an inner body (it used to be refused at trace time).

A plane gathered with `at()` inside a `dispatch` branch of a loop differentiates in reverse: the gradient is one scatter outside the `dispatch`, at the gathering branch's row, with a zero at row 0 for a lane whose branch did not gather, so no row is committed out of range.

A Mutable vector filled element by element differentiates whenever the body stores every element before it reads one: straight-line `out[0] = ...; out[1] = ...`, a nested index `out[3*i + d]`, a store on both arms of an `if`, a fill followed by a stencil, a loop bounded by a module constant. The check unrolls the (static) loops and counts the elements stored; a partial fill, a read of an element not yet stored, or an index it cannot compute keeps the launch-start value and the derivative is refused by name as before. A read of a not-yet-stored element inside a full-looking fill (`out[j] = ...; out[j] = out[j] + out[j + 1]`) used to start from zeros and is now refused.

`if cond: S; break` in a `for`: `S` (plain assignments, augmented ones included) runs on the exiting trip, with `cond` read before it, so a kernel can record a time or a trip count where it leaves. Nested `if`/`for`, a sink call or a reduction in `S`, and a second exit are refused by name.

`hawk.sum(x, over=...)` and `hawk.mean(x, over=...)` can be read back in the same kernel (`x / hawk.sum(x, over="col")`,
`x - hawk.mean(x, over="col")`, a vector payload per component): the kernel runs in stages like one that reads
`hawk.sum(x)`, the first adding into a plane the runtime owns and zeroes for every run. `policy='auto'` and
`'compensated'` work; `'ordered'`, a keyed max or min, `group=`, and a stepping or segmented kernel are refused by name.
`vjp` and `jvp` of a sum over samples keep its key, count and policy (before, they dropped them).

`jump=` is now correct when the value a switch picks reaches another comparison, a `break` or a nonlinear
function: `jvp` and `vjp` run the other side of one drawn switch (the integer input `jump_seed`, default `0`)
instead of passing the branch difference along the taken path, and refuse what that cannot follow
(`step_vjp` and rollouts over launches, a nested `for`, a read across samples, a row keyed by a rounded
differentiated value). Kernels whose switched value only reaches the outputs affinely are unchanged.

A product past a fold of 16 or a result of more than 16 elements is written as a rolled loop (`aether::rt`) instead of an unrolled expression, so `A @ B`, `transpose(A) @ A` and `lstsq` build at `n` = 16, 24 and 32 (the unrolled text failed to compile there) and keep a few registers live. The values are the same bits as the unrolled form, on the host and on the device; a kernel whose products are all under the threshold generates the same text as before. The linear algebra calls pass the library the planes themselves and fill each factor in place: an `n = 32` double `solve` uses 32 registers and 8.8 KB of local memory per thread on sm_61 (it was 255 and 33 KB), `inv`, `cholesky` and `eigh` 30 to 48 registers.

`hawk.math.mat` builds a matrix in a kernel from traced entries (`m.mat([[a, b], [c, d]])`), from row vectors (`m.mat([u, v])`) or from column vectors (`columns=True`); `A[i, j]` reads a matrix entry and `m.vec(u, v)` joins vectors. The matrix feeds `m.solve`, `m.cholesky` and `m.eigh`, its derivatives are exact, and a built matrix of more than 16 entries is written entry by entry (host, CUDA and the C target) rather than as one wide expression. A wide input plane a loop reads, or a static component of one, is read through its proxy rather than copied whole.

`build_bundle(..., emit_form=)` picks how a product, dot, sum or norm is spelled: `"auto"` (default) unrolls a site of at most 16 elements and writes a longer one as a loop, `"static"` unrolls every site (the text before this change; a wide product then fails to compile where it did), and `"rolled"` writes every site as a loop, a fast-compile mode. The forms give the same bits. A library result that an own-column store takes unchanged is written straight into the plane, so an `n = 32` double `eigh` keeps one working set of local memory (it held two) and `inv` half of what it did. The sidecar's `ptxas` rows gain `working_set_B` and a `spills` flag, and a kernel that spills or whose frame is 1.25 times its working set warns at build. On the P2000 at 1e4 lanes a double `solve` is 43, 251 and 1797 ns per matrix at n = 8, 16 and 32 (the batched cuSOLVER route: 192, 611, 3910).

A `Matrix` input given broadcast and read by a rolled product (`M @ v` with a fold past 16) is read through the caller's compact plane as it stands: no `n x n` copy per lane. At 20 x 20 in double on sm_61 the kernel went from 255 registers, 6520 B of stack and 4396 B of spill to 96 registers, 160 B of stack (the result vector) and no spill, 3.5x faster, with identical bits.

`hawk.math.chol_from(L)` takes a lower triangular matrix you built (a square-root factor from your own formulas) as the Cholesky factor of `L L^T`, for `m.cho_solve`, with no factoring: `factor, info = m.chol_from(L)`. `info` is the first column whose diagonal entry is zero, negative, NaN or infinite, and a failed lane's solve is zeros. `vjp` and `jvp` are exact in `L` (its lower triangle) and in the right-hand side; a failed lane's derivatives are zero. It has a C helper (MISRA clean, same bits as the host build) and a device spelling that reads the plane through its proxy. `cho_solve` of a matrix you built still refuses by name, and now points to `chol_from`. New in `aether::linalg`: `choleskyFrom`.

## 0.7.0

The code is the same and the generated source is byte-identical; the names for how a target is
written and wrapped are new. `hawk.emit` has a `Writer` (was `Dialect`: `render_body(..., writer=)`)
and a `Wrapper` (was `Backend`), and `hawk.targets.TARGETS` is the one table of what `hawk.build(targets=...)`
builds: `cuda`, `host` and `c` are rows in it, and the build, the package step and the compile drivers read
the row instead of comparing a target's name. `hawk.emit.BACKENDS`, `hawk.compile.HOST` and `hawk.compile.DEVICE` are gone,
`CompileOptions(backend=)` is `CompileOptions(target=)`, and the unit cache key changes once.

## 0.6.5 (2026-10-23)

A new `c` target emits a kernel as standalone MISRA C:2012: `<name>.c`, `<name>.h` and a
`<name>.embedded.json` report, serial, with a status-returning entry and a plain
structure-of-arrays ABI, bit-identical to the `native` host build and compiled with
`-ffp-contract=off`. `hawk.embedded.export(kernel, directory)` is the engine and
`hawk.build(..., targets=("c",))` the build door, alone or beside `host` and `cuda`, with the
new `embedded_profile=` keyword taking an `EmbeddedProfile`. The `c` target never enters the
eagle manifest, and `hawk.load` and `hawk.artifact.plugins` refuse a build that holds only a `c` unit. A verify pass
runs before emission: it refuses by name what the target does not build (thirteen features, among them random
draws, raw device blocks, reductions over samples and cross-sample reads (`hawk.all_samples`), active-set guards, segmented units, the
compensated sink policy, fused lanes, automatic kernels and libm functions on `Int` operands), records
the worst-case trips, operations and static bytes, classifies every runtime index as proven or
clamped, reports the floating-point domain of each division and root, and applies the
profile's opt-in caps. A text audit and the C compiler (`-std=c99` and `-std=c11`) and
cppcheck's MISRA addon then check the output; the report records the deviations. The
embedded rows need cppcheck and fail rather than skip without it.

`Kernel.source_digest` holds the sha256 of a kernel's source (`None` when it is unavailable) and
reaches the header and the report. `hawk.emit` gains a `Dialect` seam (`Dialect`, `AETHER`,
`render_body(..., dialect=)`): the traversal is unchanged and the CUDA and host output is
byte-identical except for one change: the renderer no longer emits a dead load at the sample
index (`lut_<name>_i = lut_<name>[i]...`) for a lookup or wide-input plane (`Table`, `Wide`) read
twice, nor for a rank>=1 lookup plane (a `Table[Vector[3]]`) read at all.

hawk now requires `aether-dsc>=0.2.7`, which brings `aether_dsc.c_core`, the generator whose
scalar reference functions the `c` target inlines into the unit.

## 0.6.4 (2026-10-22)

**Wheels for more platforms.** Linux aarch64 and macOS arm64 wheels (on macOS, kernels compile with Homebrew's LLVM clang; see the installation page), and Python 3.15 and 3.15t wheels for every platform (the other versions are CPython 3.9-3.14 and free-threaded 3.13t and 3.14t).

**Wide read-only inputs are read in place.** A read-only vector input wider than 32 elements that a kernel reads only by constant component is no longer copied whole per sample, so wide parameter rows no longer spill registers on the device. Results are bit-identical. A later release will choose this per kernel.

**Wide gradients are stored component by component.** A reverse-mode or forward-mode kernel that builds a wide gradient from component reads (a wide parameter row read per case) keeps one scalar per component and stores each as soon as it is ready, so the derived kernel no longer holds the whole width live: stack and spill at 12 to 32 inputs go to zero and build time stops growing with the width. Each component equals the earlier value (same summation order). The sign of an exact zero may differ, and a non-finite seed no longer turns components the case never touches into NaN.

**Gradient of a read at a runtime index.** `v[k]` with a traced `k` (a spline coefficient window, say) now differentiates as one add at that index, `bar[i].at(k) += g`, instead of a column of `width` selects per read. A local B-spline edge builds at 8 to 32 inputs in seconds with no stack, where it took minutes and hundreds of kilobytes of spill. Read a read-only input plane at a runtime index as `name[i].at(k)`; no copy of the row is made.

**`hawk.math.index(x, n)`.** Turns a float into an index, truncated and clamped to `[0, n)`. The clamp can hide an index bug, and an index outside the extent is not otherwise checked on read or write.

**Compile limits.** A translation unit over 8 MiB is refused before it is compiled (`$HAWK_COMPILE_SOURCE_BUDGET`, 0 disables), and a compiler subprocess is stopped after 1800 s (`$HAWK_COMPILE_TIMEOUT`, 0 disables).

**A `for` over a wide plane with `dispatch` reverses as a rolled loop.** A `for` that reads a wide plane at a runtime index, with a `dispatch` anywhere in its body, reverses as a rolled loop that commits the gradient once per iteration (`vjp`; a `dispatch` in a loop body also differentiates forward), so a rolled spline layer builds at 8 to 32 inputs with no stack or spill. Second order through that reverse is refused, as for any loop that commits per iteration.

**`vjp` through a `for` with a `break`.** A `break` in the middle of the body is now differentiated: the exiting iteration is reversed as the tail form through a select on the exit condition (one body plus a select per iteration). The forward kernel is unchanged; the derived loop's count now includes the exiting iteration.

**Reverse over reverse through an accumulator loop.** A sum that reads no earlier carry now differentiates twice and matches a difference of the gradient. A recurrence still refuses by name; take its second order with `jvp(vjp(k))`.

**`param_planes(kernel, per_cell=True)`.** Each sample reads its own cell of a parameter plane, named by an `i32` per-sample plane `param_cell`, so one launch runs many parameter values (the kernel is named `<name>_params_cells`). Its `vjp` gives the gradient of each cell by the scatter a table read already has. A kernel with reductions of its own or a `jump=` plan is refused.

**Fixed: `param_planes` kernel with a per-iteration gradient in a `for`.** A kernel read through `param_planes` that also commits a per-iteration gradient in a `for` failed inside the rewrite; it is now refused by name.

## 0.6.3 (2026-10-20)

**Cells are the only record of a reduction over samples, and a reduced value can be read later in the body.** A kernel that reduces over samples is bound by its cells (`t` of shape `(1,)`, or `(columns,)` for a wider cell); `hawk.run` owns the row scratch (made once per sample count), launches, and finishes the rows on the host in eagle's ordered tree, bitwise the cell eagle's `ordered` policy gives. The sidecar no longer carries `sample_sums`; `cells` is the record, and a kernel with cells declares `exec_access = "mapreduce"` with its op (`sum` or `max`), so a bundle holds only kernels of one execution axis. `z = x / hawk.all_samples(x).sum()` builds as launches run in sequence, `<name>`, `<name>_2`, ...: each later launch reads the earlier cells as one-cell `lookup` planes, and a per-sample value it needs is computed again there. The first launch's sidecar lists every launch under `stages` (`kernel`, `cells_in`, `cells_out`, `recomputed`) and every cell under `cells`; a kernel that reads no reduction is one launch, unchanged. `hawk.run` runs the launches with the host finish between them; a cell only a later launch reads is the kernel's own, so the caller binds only its outputs. Each launch is its own compile, so a change after the cut recompiles only the later launch. Derivatives are taken on the whole kernel and then split; the derivative of a sum over samples read in the body is the sum of its adjoint, and a max or min refuses. A reduction inside a `for` still refuses.

**Gradients through a parameter-dependent switch, `@hawk.kernel(jump=...)`.** With `jump=<width>`, `vjp` and `jvp` differentiate an `if`, a conditional expression or `where` comparing a differentiated value (`x < t`, `<=`, `>`, `>=`, combined with `land`/`lor`/`not`, nested, entrywise on a vector, or inside a `for` body) as the smoothed loss: a sample within `sqrt(5) * width` of the switch passes on the jump between the branches, weighted by an Epanechnikov kernel of standard deviation `width`; farther samples cost one comparison. `jump="h"` reads the width from a `Param[Scalar]` (no rebuild per width, no gradient for it) and the derivative also writes spread cells `jump_sd<i>_0/1/2` for each switch outside a loop (sum of `l - r`, of its square, and the count). The primal kernel and its digest are unchanged, and a kernel without `jump=` derives exactly as before. The derived sidecar lists the switches under `derivative.jump` (each with the comparison it came from as `group`, and its loop). A `dispatch` whose selector is a select between two branch indices is no longer clamped. Refused by name: `==`/`!=` on a differentiated value, a `break` depending on one, a rounding or integer cast before the comparison, a second derivative of a `jump=` derivative, and a width that is not a positive number, `"auto"` or a `Param[Scalar]`. `jump="auto"` picks each comparison's width from the batch, `0.02·√12` times the standard deviation of `l - r` (a vector comparison's entries pooled), in a first stage of the derived kernel that sums `l - r`, its square and the count into the cells `jump_sd<g>_0/1/2`; the second stage writes the width it used to `jump_h<g>`. One derived kernel serves every batch. A switch inside a `for` takes a number or a `Param` width.

**Removed: `Accum`, `Reduce`, `.add`, `.contribute`, `.write(at=)`.** Declare `Mutable[...]` (or `WideOut[...]`) and use `hawk.all_samples`: `hawk.all_samples(bins)[key] += term` accumulates by key, `hawk.all_samples(buf)[key] = v` stores by key, and `total = hawk.all_samples(term).sum()` (or `.max()`, `.min()`, `.mean()`) reduces over samples. `x.add(v)` with no `at` is `x += v`; `buf.write(v)` is `buf = v`. `hawk.Accum` and `hawk.Reduce` raise an error that names the replacement, as do `.add`, `.contribute` and `.write` on an output. Forward mode (`jvp`) through a max or min over samples is refused, as reverse already was.

**Reductions and `hawk.all_samples`.** A value's own axes reduce with `.sum/.max/.min/.mean(axis)` (`axis` is a number, `"components"`, `"rows"` or `"columns"`), `hawk.math.sum/mean`, and the views `.components`, `.rows`, `.columns`; `axis="samples"` on one sample's value refuses and names `hawk.all_samples`. `max(a, b)` and `min(a, b)` on traced values are `hawk.math.max/min` (a tie keeps the first operand). `total = hawk.all_samples(x).sum()` (also `.max()`, `.min()`, `.mean()`) stored to a `Mutable` writes one row per 32 samples (sum and mean: with `_comp`; max and min: exact), listed in the sidecar under `cells`; a kernel reduces with one op. The derivative of a sum over samples broadcasts its adjoint; a max or min refuses.

**A parameter's gradient is summed in the derived kernel.** `vjp` of a `param_planes` kernel writes each parameter's gradient `bar_<name>` as one sum per 32 samples (a warp), plus its compensation term in `bar_<name>_comp`: `ceil(n/32)` values each instead of `n`, in the same kernel as the per-sample `bar_x`. A row is a fixed compensated tree over its 32 samples, bitwise across launches, and the host gives the device's rows within rounding. The sidecar lists these planes under `cells`. Add `bar_<name>` and `bar_<name>_comp` over the rows to get the gradient. A launch covers whole rows (its first sample is a multiple of 32), and the segmented, active-set and persistent entries refuse such a kernel.

## 0.5.1 (2026-10-17)

**One `HostKernel` shared across threads is safe.** In 0.5.0 `hawk.runtime.run` bound and launched in two steps, so a second thread calling `run` on the same kernel could rebind its planes between the two and the first thread's launch then wrote to, or read from, the wrong arrays (wrong results, and heap corruption with unequal sizes). It hit anyone calling one loaded kernel from several threads, such as an eight-thread framework call. `run`, `bind_all` and `launch` now hold a per-kernel lock for the whole call.

**Nested-derivative host kernels no longer read a stale value under GCC.** A host kernel with a termination guard, differentiated twice (`jvp` of `jvp`, as `jacfwd` of `jacfwd` emits), could read a stack slot it had not written when built with GCC 11.5 or 14.3, so its result was wrong or changed between calls. The fix is in aether-dsc 0.2.4, now the minimum; 0.5.0 users get it by upgrading aether-dsc. Vectorised loops and speed are unchanged.

**Fused, persistent and range launches now agree within floating-point rounding, not bit for bit.** The compiler may contract a multiply-add differently in each entry; step counts and flags stay exact.

**Derivatives of derivatives, to any order.** `vjp` and `jvp` of a derivative kernel (any mix, up to three levels) name each level's planes apart (`bar_x`, `bar2_x`, `bar2_bar_x`, `dot3_x`) instead of clashing on the primal's names; each plane is found under its own prefix, in float64 and float32, on the host and the device.

**`param_planes` reaches uniforms read inside loops.** A `Param` read in a loop body is promoted to a one-cell plane like any other, the loop is rebuilt over it, and its `vjp`, `jvp` and second-order routes match the `Param` kernel.

**Two examples, with notebooks and a benchmark card.** The autodiff-against-torch and hybrid orbit examples (moved here from raptor-core) show hawk gradients inside a torch program and a model with shared weights as one `Table`.

**NumPy 1.26 or newer.** The package declares `numpy>=1.26`, the oldest NumPy the host route and the examples are tested with.

**docs-fresh tells its failures apart.** `tools/docs_fresh.sh` exits with a different code for stale docs, a missing card and a missing tool. The CI test steps point at the eagle checkout, so the docs-fresh card tests run there instead of skipping.

**Docs.** The Colab and Kaggle setup cell installs the CUDA 12 or 13 extras, can test a release candidate and upgrades the family's own packages, and the notebooks are checked in a Colab-like environment. The capability map names JAX among the certified zero-copy frameworks. Pages actions moved to the Node 24 releases.

## 0.5.0 (2026-10-14)

GCC 13.1-13.3 and 14.1-14.2 miscompile a conditional call of a function that has masked
vector variants (fixed in GCC 13.4 and 14.3). aether-dsc 0.2.3, now the minimum, avoids
it automatically by declaring no masked vector-math variants on those compilers, and
hawk reports the affected loops (an interchanged trip loop with a math call, under
`native-vector-math`) as not `vectorised`. Only loops with a conditional math call run
scalar there, and on GCC 12, which never if-converts such a call; everything else stays vectorised, and no compile flag is added.

Every `for` loop of a `sample_local` kernel runs interchanged on the host: the trips
outside, a tile of samples inside, the carried values in lane arrays. The tile spans
eight vector registers of the kernel's float type (64 float64 or 128 float32 samples
under AVX-512), so a dependent loop body keeps eight chains in flight and the lane loop
vectorises whatever the trip count. A sample's own `break` or runtime trip count stops
it in its lane; a nested `for` stays each lane's own loop. Under `native` and
`portable` the results are bit-identical to the per-sample loop, which
`-DHAWK_HOST_INTERCHANGE=0` still builds. `vectorised` (on a host `Source`, in
`kernel_cost()` and per `dispatch_costs()` branch) reports these loops as vectorised;
a loop pair that reads a tape or another loop's count, and a loop inside one `switch`
case, keep the per-sample loop and the unroll limit.
Host-compiler discovery honours the standard `$CXX` (precedence: `$HAWK_CXX`, `$CXX`, `g++` on `PATH`, zig); an unresolvable `$CXX` falls through, and the not-found error names every candidate tried.

`build()` and `build_bundle()` take `literal_table=` (default `False`). On, the device
source reads its `double` literals from one `__constant__` table per translation unit,
the same bits as operand immediates; off, the device code is byte-identical to before.
It pays on architectures that issue a move pair per literal (sm_90); a `float32` build
ignores it.

`hawk.ir.dispatch_costs()` takes the host profile, and reports `fused_vectorised`
only for a sample-local kernel whose branches either call no library math or are built
under `native-vector-math`: under an exact profile `exp`, `sin` and the like stay scalar,
so the fused host loop no longer counts as running every branch in lockstep.

An automatic kernel's `_persist` entry runs warp-converged. At each chunk head the
lanes of a warp without a sample claim the next ones together: one ballot, one
`atomicAdd` on the sample counter by the warp's leader, the base shuffled out. A lane
whose sample finishes mid-chunk waits, masked, for the next head; the step body holds
no atomic and no warp collective. The chunk length is a new trailing launch argument,
`hawk_chunk` (`uint32`, after `hawk_stepsum`; a power of two, 0 runs each sample
whole), and the entry is launched in whole warps. The slot pair now counts each
warp's slots at each head (32 lanes times the chunk), so steps over slots is the
run's slot fill. Results are bit-identical to the fused entry for any chunk, and the
entry holds no more registers than before. The sidecar of a stepping kernel gains
`fp64_ops_ir`, one step's 64-bit floating-point operation count from the IR.

The `_persist` entry writes a sample back at the next chunk head instead of where it
ends: a lane whose sample exits or spends its budget only marks it in its trip count,
and the warp's ending lanes commit together at the head, ahead of their claim, instead
of one lane at a time in a branch of the step. The commit reads the carried values and
rebuilds the loop's finish flag from the trip count, so the entry holds no more
registers; a kernel committing a value the step neither carries nor sets as that flag
keeps its commit in the chunk. Results stay bit-identical to the fused entry.

## 0.4.0 (2026-10-09)

**Free-threaded CPython, GIL-free.** The compiled core now declares free-threading
support, so on 3.13t and 3.14t hawk runs without the GIL and the GIL stays off after
import. The compile drivers, the compile cache and hawk's Python-side state are
thread-safe: any number of threads may build, compile and cache concurrently, distinct
objects need no synchronisation, and one stateful object shared between threads is
memory-safe with its calls serialised (the order of those calls is yours to decide).
CI gained free-threading stress legs, and the package tests against the shared
conformance harness in `raptor-core` 0.3 (the `test` extra now asks for
`raptor-core>=0.3`).

The sealed-path compile cache is now keyed on the user headers a kernel includes, so
editing a header you include recompiles the kernel; that path also gives a hint when
the address-space cap is what stops a compile.

New tutorial 07, "gradients through branches and stops", with tests that pin hawk's
tie conventions at a branch and at a stop.

A per-sample plane whose shape reads both as component-major `(w, N)` and as
sample-major `(N, w)` (a `(w, w)` array, or a square matrix head with
`N == R == C`) is now refused, naming the argument, its shape, both readings
and the fix; before, it was silently taken as component-major, which transposed
a C-contiguous sample-major array. Say which axis holds the samples, zero-copy:
per call with `hawk.run(..., layout="samples_first")` or
`layout="samples_last"` (also `HostKernel.bind_all(..., layout=...)`), or per
array with the new `hawk.samples_first(x)` / `hawk.samples_last(x)` markers,
which work for any shape, are refused when they contradict the shape, and win
over the call's `layout=`. The markers follow a small protocol shared with
eagle (`__raptor_samples_axis__` plus `.array`), so each package accepts the
other's. Shapes that are not ambiguous behave as before.

## 0.3.1

Wheels now cover CPython 3.9 through 3.14, plus the free-threaded 3.13t and
3.14t builds (manylinux_2_28, x86_64); `requires-python` is now `>=3.9`.
Free-threaded wheels first appeared here; 0.4.0 declares GIL-free support for
them. No API changes.

## 0.3.0 (first public release)

hawk is the RAPTOR family's kernel-authoring layer: a Python DSL for
writing a kernel once, deriving its forward- and reverse-mode derivatives,
and compiling it at run time for host or device through the eagle runtime
and aether.

Compiles kernels through NVRTC at run time, picking the CUBIN or PTX image
the installed driver can actually load rather than hard-coding one target,
and records the real device-image format and extension produced in
manifests and sidecars. Runtime arguments are validated — dtype, shape,
contiguity and writability — before any native call, with every problem
listed in one error.

Settles the public surface: every public name now has one canonical
import path (math functions under `hawk.math`, `Terminated` and
`HawkError` at top level), pinned by a public-API test so a future
internal reshuffle cannot change it silently.

Derived kernels now honour termination: a derived kernel of a kernel that
declares `terminated` takes a `terminated=` argument too (pass the same mask
you pass to the original kernel), and a
terminated sample now skips its kernel's work entirely rather than only
being excluded from the result. `Guard(active_set=True)` lets a kernel run
over eagle's active-set index map instead of the full sample range, so
live samples stay packed in warps as a population shrinks.

A sample can leave a loop early: `if cond: break` as a top-level statement
of a `for` over a compile-time `range` lowers to a real per-sample exit on
host and device. Forward mode differentiates every `break` position; reverse
mode supports a `break` that is the first or last statement of the body.
`while` stays refused (write a capped `for` with `if lnot(cond): break`).

Licensed under Apache-2.0, with a documentation site (install
including a pip-only path, quickstart, tutorials, examples, and the API
reference).

This is hawk's first public release.

The NVRTC device compile finds CCCL under `include/cccl` and `targets/*/include/cccl` as well as `include`, prefers the CUDA root of the NVRTC library actually loaded, and accepts both CCCL wheel layouts.

With no GPU reachable a device artifact is PTX at the toolkit's minimum compute arch (a virtual `compute_<N>` arch), a device newer than the toolkit gets PTX at its maximum, and a device older than the toolkit's minimum is refused with its name, arch and toolkit; `device_arch=` and `$HAWK_CUDA_ARCH` are checked the same way.

The device probe reads the current CUDA context's device, falling back to the first ordinal only when no context is current.

The nvcc host compiler is no longer forced to `/usr/bin/g++`: `$HAWK_NVCC_CCBIN`, else the caller's own `NVCC_PREPEND_FLAGS`/`NVCC_CCBIN`, else nvcc's default; its identity is part of the device cache key.

Cache writes go to a private temporary in the slot and are moved into place, so a concurrent reader never sees a partial artifact or record; the host cache key includes the C library version.

The package requires a Python supported by its classifiers (`requires-python` raised to match).

The `_persist` entry no longer runs an atomic per sample on the `hawk_steps` cell or the finish counter: each lane keeps its longest trip count and its finish count in registers and reports both once at exit, warp-reduced, into the same cells (same values, same bits).

Both fast entries (`_range`, `_persist`) of a self-finishing kernel count a
sample that is already finished on entry into the finish counter, as the
step's finish epilogue counts one that finishes during the run: the caller
zeroes the counter and reads the batch's finished count after the launch,
with no separate count of the mask. The sidecar (and plugin) declares this
with `entry_counts_finished`.

An automatic kernel's `_persist` entry runs its lanes in chunks of 32 steps
(`PERSIST_CHUNK`), and a lane whose sample finishes takes the next sample at
once, inside the chunk. The loop has no warp-wide synchronisation any more
(no `__syncwarp`), so it is correct however the GPU schedules the threads of a
warp. Its loop counters, and those of the `_range` entry and of a fused body's
runtime-count loop, are 32-bit (`hawk_clamp_count` caps a count at the int
range). A step of at most `SHORT_DEVICE_STEP_OPS` (128) operations unrolls the
`_persist` chunk loop and the `_range` step loop by 4. Results are
bit-identical; the GPU perf card records the speed.

Both fast entries take one more trailing argument, `hawk_stepsum`: a
nullable `uint64` cell into which the launch adds every step it runs (one
atomic per warp). A caller passing argument lists by hand adds it after
`hawk_steps`. A stepping kernel's sidecar (and its plugin) carries `step_ops`,
one step's operation count, for the launching runtime; the emitted code does
not read it.

The native module links the C++ runtime statically only when the toolchain
has a static `libstdc++`.

With no cuda-bindings installed, the device-arch resolver reads the running
GPU's arch from the CUDA driver library (through `ctypes`, no extra package)
before falling back to `sm_61`, so a newer GPU no longer gets kernels it cannot
load.

The default x86-64 host profile, `native-vector-math`, now compiles with FMA
contraction (`-ffp-contract=fast`): `a*b + c` becomes one fused
multiply-add, which rounds once instead of twice. Results are as accurate or
more, but no longer bit-identical to the exact profiles; `native` and
`portable` keep contraction off and stay bit-identical to the scalar build
(`hawk.compile.toolchain.EXACT_HOST_PROFILES`). Request one of them wherever
results must match bit for bit. Code that relies on exact rounding is
protected whatever the profile: the `compensated` sink's two-sum pins its
operands with `AETHER_FP_BARRIER`, so the compensation stays exact (pinned by
`test_compensation_stays_exact_under_fma_contraction`), and aether's vector
math stays contraction-free. Bit-identity tests now pin the `native` profile;
`test_the_fast_profile_is_within_its_derived_bound` gates the fast profile
with an error bound derived from the step's operation count.

A fused-step kernel's host build (`steps=K`, `steps="auto"` and the plain
`@hawk.kernel` default) runs its fused side as TILES: per tile of samples the
carried values sit in cache-resident lane arrays and each trip advances every
live sample of the tile in one vectorised loop, a finished sample keeping its
values, until the tile has no live sample or the launch's steps are done.
Under an exact host profile results are bit-identical to the per-sample
fused loop it replaces (same operations per sample, same order), the device source is
unchanged, and the tail break and the cap rule are untouched. The tile size
comes from `hawk.emit.host.host_tile_rule` (half of L1d, or of L2 for large
carry sets, in whole 64-sample blocks, clamped to 64-1024), recorded as a
comment in the emitted source; the entry's shared object exports the tile as
`<name>_host_tile` so a runner can tell the shapes apart. Building with
`-DHAWK_HOST_INTERCHANGE=0` (`build_bundle(..., defines=...)`) builds the SAME
source's per-sample loop. A kernel that is not `sample_local`, one whose step
holds a second lowered `for`, and an active-set kind keep the per-sample loop.

A ``KernelKind`` subclass now INHERITS its base's vocabulary entries and
seam fields (``output``/``sink``/``guard``/``quantities``/``compile_hook``),
most-base first — ``class Perturbed(Orbit, slug="perturbed"): ...`` carries
``Orbit``'s vocabulary forward and the extended kind works end to end
(trace, compile, run on host and device, derivatives), rather than the
vocabulary silently dropping. A class's own body adds entries and may
override a seam field; one it leaves unset keeps the nearest base's value,
never Kind's own bare default. Re-declaring an inherited vocabulary entry is
fine with an EQUAL resolved declaration; a differing one refuses, naming the
entry, the base, and both declarations — a diamond where two bases disagree
on the same entry refuses the same way, and the existing guard-mask check
(a guard's mask must be a `terminated`-form entry of the vocabulary) now
sees the MERGED vocabulary. `Kind.extend(slug, vocabulary=..., **seams)` is
the instance-form twin: same merge, same refusal rules, the same `Kind` the
class form would build for the same inputs.

`hawk.math` gains numpy's element-wise set, on host and device: `exp2`
`expm1` `log2` `log10` `log1p` `cbrt` `hypot` `power`/`pow`, `sinh` `cosh`
`asinh` `acosh` `atanh`, `ceil` `trunc` `round` `rint`, `absolute`/`abs`
`sign` `copysign` `fmod` `remainder` `fdim` `fma` `clip`, `isnan` `isinf`
`isfinite` (bool), and `erf` `erfc`. Each is an IR op with an aether spelling
and a derivative rule (zero for the rounding family, `sign` and the class
tests). `round` is C's (halves away from zero; `rint` is numpy's `round`),
`remainder` numpy's floor-mod. Every element-wise function, these and the
existing ones, takes vector and matrix operands as `+` does (equal shapes or
one rank-0 operand); a class test or a comparison on a matrix is a bool
matrix, which `where`/`select` take as a per-entry mask.

`hawk.runtime` now checks every bound argument against the kernel's OWN
declaration — dtype, shape, C-contiguity, writability — before taking its
address, for all three roles that used to trust it blindly: a
`Table[...].at()` lookup's integer index, a `Reduce(...)` output's element
count, and a `Terminated` mask's dtype. A wrong binding there used to run
anyway, either returning garbage (an `int32` index decoded 8 bytes at a
time out of a 4-byte-stride buffer) or segfaulting (a `Reduce("sum")`
output sized 1 instead of one slot per sample is an out-of-bounds write
for every sample past the first); `HostKernel.bind_all` (hence `run`) now
refuses instead, naming the kernel, the argument, what was expected, what
was given, and the fix.

`hawk.runtime` binds ONE sample: a plane whose shape is its per-sample head
(a 0-d array for a scalar plane, `(w,)` for a vector, `(R, C)` for a matrix)
binds at its own address as a batch of one and is written in place
(`plane_layout` answers `"single"`). A shape that is also a batch stays a
batch (`(1,)`, `(w, 1)`, `(1, w)`, `(w, w)`). A call mixing one sample with a
batch, and a Python number bound to a plane, are refused naming the argument
and the fix. `plan_view` also projects a matrix output's `(rows, cols)` as
`mat_shapes`. The host-vs-device tutorial debugs one trajectory on the CPU and
runs the same code on a million samples on the GPU through `eagle.plan.auto`.

`hawk.artifact.plugins(bundle, *, device_loader=None)` assembles every kernel
of a bundle into the plugin `eagle.plan` takes, `{name: plugin}`: its
`plan_view` declaration, the host entry's address (after `hawk._core.HostLibrary`
checks the object's ABI tag and layout), and, given a device loader
(`eagle.registry.load_manifest`), the device function, with everything they
point into held alive on the plugin. hawk still imports no eagle.
`eagle.deploy(kernel)` (the same function as `eagle.plan.auto`) uses it, so the
host-vs-device tutorial builds its plans with one call. The quickstart's GPU
cell is `eagle.deploy(scale).run(...)`, and the tutorial runs its one trajectory
and its million through `eagle.simulate`.

`@hawk.kernel(steps=K)` is the decorator form of `hawk.steps`: it traces the
kernel and returns `hawk.steps(kernel, K)` (named `<name>_x<K>`), so a step
kernel that finishes its own sample takes `K` steps per launch with its state
held in registers, bit-identical to one step per launch on the host (on a GPU,
fused multiply-add contraction may differ by an ULP). `steps=1` (the
default) is the plain kernel. A `steps` that is not an int >= 1, and a kernel
`hawk.steps` refuses, are refused at decoration naming the kernel.
`hawk.kernel` called with keywords only (`hawk.kernel(kind=..., steps=...)`)
now returns the decorator. Kernels decorated without `steps=` emit exactly the
same source as before.

`hawk.steps(kernel, "auto")` and `@hawk.kernel(steps="auto")` build ONE
kernel, `<name>_xauto`, whose number of steps per launch is chosen at run
time: the fused loop has the static bound `hawk.ir.steps.AUTO_K_MAX` (64) and
reads its trip count once per launch from the reserved `lookup` word
`fused_steps` (one `int32`, written by the runner on the device and never
bound by the host, like `finished_count`), clamped to `[0, 64]`. A launch
with `fused_steps[0] = k` takes exactly `k` steps for `0 <= k <= 64` (a larger
word runs 64, a negative one none), and a sample that finishes earlier
stops at its own finishing step. The sidecar records `finish.steps = "auto"`
and `finish.steps_max = 64`; the kind is unchanged (build under
`Guard(active_set=True)` for compaction) and the kernel keeps its single
step's access class. Host results are bit-identical to one step per launch
for every sequence of `k`; on the device nvcc's default FMA contraction is
kept, so device results may differ from one step per launch by an ULP where a
multiply-add is contracted differently. A `steps` that is neither an int
>= 1 nor exactly `"auto"`, a parameter named `fused_steps`, and a derivative
of the auto kernel are refused naming the kernel. The emitted entry reads the
word once and branches on it for the whole launch: a word of 1 runs the single
step's own straight-line body (the plain kernel's text, vectorised on the
host), any other word the fused loop, so a one-step launch costs what the
plain kernel costs and is bit-identical to it on both targets.

`steps="auto"` is the default. `@hawk.kernel` without `steps=` builds the
automatic kernel for every kernel `hawk.steps(kernel, "auto")` admits (it
finishes its own sample, commits only `Mutable` planes and has no parameter
named `fused_steps`), under the author's own name (no `_xauto` suffix), with
the plain single step as `.step`. `eagle.until_done` paces it; any other launch
takes exactly one step (eagle binds the word to 1 when the caller does not).
`vjp`/`jvp` and `hawk.steps` of such a kernel derive from its single step
(the explicit `steps="auto"` kernel, named `_xauto`, keeps refusing a
derivative). `steps=1` opts out: the plain kernel, always. Every kernel auto
does not admit emits exactly the same source and sidecar as before.
`hawk.ir.steps.admits_auto` and `default_steps` state the rule.

Host builds now vectorise. The host target compiles at `-O3` under a
`native` profile (`-march=native`, for run-time builds and the cache; the
cache key names the CPU) or a `portable` one
(`-march=x86-64-v2`, for shipped artifacts), selected by
`build_bundle(host_profile=)`, `CompileOptions(host_profile=)` or
`$HAWK_HOST_PROFILE`. A `sample_local` kernel's per-sample loop is now
emitted in a form the compiler vectorises across samples; FMA contraction
stays off, so under these two profiles results are bit-identical to before. Under AVX-512 the loop
widens its `terminated` guard to one float64 lane per sample, so it runs 8
samples per register without spilling. An active-set loop stops at the live
count as its bound, and a tile whose map is the identity (eagle's reorder)
runs the contiguous vector loop.

On x86-64 the default host profile is now `native-vector-math`: `native`
plus aether's vectorised double-precision math (`-DAETHER_HOST_VECTOR_MATH
-fno-trapping-math`), so a per-sample loop that calls `exp`, `log`, `pow`,
`sin`, `cos` or another transcendental function vectorises instead of
staying scalar. Those functions are then aether's packet math, within 1 to 3
ULP of glibc (per-function bounds in aether's
`backend/cpu/simd/math/PacketMath.h`), so host results that involve them are
no longer bit-identical to libm or to the device; arithmetic and `sqrt` are
unchanged. For libm bit-identity, request `host_profile="native"` (or
`HAWK_HOST_PROFILE=native`). On other architectures the default stays
`native`. The profile is part of the compile-cache key, so entries cached
under the previous default are not served under the new one. The
`native-vector-math` key now also names the CPU, as the `native` key does.

Breaking: a Mutable is a plain variable in a kernel body; `x.prior` and
`x[...] = e` are replaced by reading and assigning `x` (the old spellings
raise with the rewrite).
