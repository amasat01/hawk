# API reference

hawk's public Python surface, by subpackage. The authoring names
(`hawk.kernel`, the declarations, `hawk.steps`) live at the top level and
the math vocabulary, including the quaternion helpers and the random
distributions, at `hawk.math`. `hawk.native` is the
escape hatch: a function whose body is your own text per target, for code the vocabulary cannot spell.

The compiled `hawk._core` extension and the IR internals are implementation detail and not documented here; they may
change between releases. The compiled backend libraries are reached only through `hawk.backends`, `hawk.targets` and
`hawk.artifact`.

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk
   hawk.math
   hawk.geometry
   hawk.ext
   hawk.diff
   hawk.diff.event
   hawk.backends
   hawk.targets
   hawk.runtime
   hawk.plans
   hawk.artifact
```

## The authoring names

The declarations a kernel is written in, and the top-level functions. Each has its own page.

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.kernel
   hawk.Kernel
   hawk.function
   hawk.native
   hawk.steps
   hawk.chain
   hawk.scatter
   hawk.sample_position
   hawk.resolve_dispatch
   hawk.samples_first
   hawk.samples_last
   hawk.Value
   hawk.Quantity
   hawk.Scalar
   hawk.Index
   hawk.Int32
   hawk.UInt32
   hawk.Quat
   hawk.Vector
   hawk.Matrix
   hawk.Param
   hawk.Meta
   hawk.Mutable
   hawk.Table
   hawk.Grid
   hawk.Sorted
   hawk.Staged
   hawk.Wide
   hawk.WideOut
   hawk.Terminated
   hawk.HawkError
```

## Reading what a kernel body computes

Three things serve a host that builds kernels from conditions its users write. `hawk.ext.PlaneType(shape, dtype, tag=None)`
is the type of a plane or a value (`.shape`, `.dtype`, `.tag`; `None` for a plain number), the one `Output.returned` takes and
`Value.ttype` returns. `table.extent()` (`table.extent("row")` when the axes are named) is a traced integer: the declared size
of the axis, or the extent bound at run time. `hawk.ext.operation(v)` names the operation that computed a traced value
(`"lt"`, `"abs"`, `"sub"`, `"input"`, ...) and `hawk.ext.operands(v)` gives the values it was computed from; both only read.

A condition `r < r_min` becomes the signed function `r - r_min`, and `abs(x) < tol` the `x` inside the `abs`:

```python
@kernel(kind=Kind("residual", output=Output.returned(PlaneType((), "f64"), slot="out")))
def signed(r: Scalar, r_min: Scalar):
    lhs, rhs = hawk.ext.operands(r < r_min)
    return lhs - rhs


@kernel(kind=Kind("inner", output=Output.returned(PlaneType((), "f64"), slot="out")))
def inner(x: Scalar, tol: Scalar):
    lhs, _ = hawk.ext.operands(abs(x) < tol)
    (argument,) = hawk.ext.operands(lhs)   # hawk.ext.operation(lhs) == "abs"
    return argument
```

## Kernels written in C++

`hawk.raise_kernel(request, name)` raises the C++ kernel `name` into a hawk kernel that differentiates, builds and runs like one written in hawk. `request` is the path of a compiler response file or a mapping of the build: `entry`, `roots`, `include`, `define` and `std`. The library of the target does the raising and states what it refuses.

`hawk.write_kernel(kernel, name=None)` is the way back: it returns the C++ text of a kernel, or of what `hawk.diff.jvp` and `hawk.diff.vjp` return for one, as an author would write it, in a function called `name` (the kernel's own name, or `<primal>_jvp` / `<primal>_vjp` for a derivative), which `hawk.raise_kernel` raises into a kernel of the same IR digest. The library of the target writes the text and refuses, by name, a construct it has no C++ spelling for.

`hawk.write_derivative(source, kernel, wrt=..., direction="forward")` does the whole way for a build: `source` is C++ text, a file path, a `hawk.Portion(path, first, last)` (lines `first` to `last` of a file) or a list of them (one translation unit), `direction` is `"forward"` or `"reverse"`, and the result is the derivative as C++ text led by one record line (the kernel, direction, inputs, the IR digest of the raised kernel and the function name). `hawk.derivative_record(text)` reads the record and `hawk.derivative_is_current(text, source)` raises the kernel again and tells whether the digest still matches, so an edit of a comment or the layout leaves a derivative current. The same is on the command line, `python -m hawk derive <source file or file:first-last>... <kernel> --wrt a,b [--direction reverse] [-I dir] [-D N=V] [-o out.h]` (rewriting `out.h` only when its bytes change) and `python -m hawk derive --check <derivative file> <source file>...` (exit 1 with the command that regenerates a stale one), and in CMake: `include("$(python -m hawk cmake-dir)/HawkDerive.cmake")` gives `hawk_derive(TARGET t SOURCE file KERNEL name WRT a;b)`, which writes the derivative into the build tree before `t` compiles. The dependency file (`--depfile`, and CMake's own) names the source files and the project headers the raise read, so a build regenerates the derivative when one of them changes.

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.raise_kernel
   hawk.write_kernel
   hawk.write_derivative
   hawk.derivative_record
   hawk.derivative_is_current
   hawk.Portion
   hawk.DerivativeRecord
```

## Running a kernel on the host

`hawk.load` opens a built kernel (a `LoadedKernel`), `hawk.run` runs it once, and the verbs below plan it, bind its planes and launch it as often as needed. `hawk.deploy(kernel)` builds a kernel into a plan, and calling a plan (`plan(x, a=3)`, which is what `kernel(x, a=3)` does) binds the arrays, launches once and returns what the kernel returns. Every one of these forms binds through `Plan.bound`.

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.plan
   hawk.deploy
   hawk.HostTeam
   hawk.HostSerial
   hawk.DeviceKernel
   hawk.Partition
   hawk.asarray
   hawk.to_numpy
   hawk.device_props
   hawk.DeviceProps
   hawk.host_threads
   hawk.set_host_threads
   hawk.synchronize
   hawk.Stream
   hawk.Event
   hawk.banded_pack
   hawk.banded_unpack
```

## Running a model until it is done

`hawk.until_done` binds a plan, a kernel or a list of them run as one step and makes the loop that runs every sample to done; `hawk.simulate` runs it and returns the state. `hawk.ActiveSet` states how a runner compacts a kernel built over an active set, or makes the map and count that a plain launch of such a kernel runs. With `record=True` (and optionally `window=`, `memory_budget=` and `steps_reverse=`) a run keeps what its reverse pass needs, for a kernel built with `hawk.deploy(kernel, record=True)`, and `hawk.reverse` takes the `record` of the runner or of the result and returns the gradients of the cotangents you give, by plane name.

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.until_done
   hawk.simulate
   hawk.ActiveSet
   hawk.reverse
```

## Recording launches into a graph

A graph records launches, conditionals and forks once and replays them as one; Python is recorded only as a `hawk.host_step`. Write one by hand (`g.add(bound)`, `with g.parallel() as p`, `with p.branch() as b`) or with `@hawk.Graph.builder`, which runs a function once: a kernel call inside it is recorded and returns its output arrays, and `g.result` declares what `g(n)` gives back after replaying `n` times. In a builder, `if`, `elif`, `else`, `while`, `for _ in range(cap)` that opens with `if not c: break`, and `match` on a one-element `int32` or `uint32` array (or a `hawk.SkipGuard`) become conditionals of the graph, read at every replay; any other condition is a Python value, decided once at build. `hawk.skippable(step, guard)` and `hawk.repeat_while(step, guard, max_iters)` are the same conditionals over a step you add by hand. Leaving a `with g.parallel()` is the join: no edge is ever declared, the library orders the branches by the planes they touch and refuses two that race, and `b.wait(array)` orders a branch after the earlier branches that write the array. `match` on a cell takes integer cases and an optional `case _`; `g.update(a=0.3)` or `g.update({"label.a": 0.3})` changes a value a launch binds by value, between replays, with no new record (not on a graph made with `record=True`). `g.bind(**arrays)` takes new arrays of the same shape and dtype for a builder's parameters with no new record.

`hawk.reverse(graph.record, cotangents, wrt=None)` over a graph made with `record=True` (a builder's kernel calls are built with their vjp; a plan added by hand is made with `hawk.deploy(kernel, reverse=True)`) returns the gradients of the cotangents, by plane name, through forks, conditionals and `while` loops as they ran at the last replay. `wrt` selects inputs; a plane bound by a Python number has no gradient and is refused by name (a recorded graph is reversed with respect to arrays: pass it as a one-element array). A built graph is drawn from what the library describes: `str(g)` and `g.show()`, `g.to_mermaid()`, `g.to_dot()`, `g.edges()`, `g.schedule()`, `g.node_labels()` and `g.num_nodes()`.

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.Graph
   hawk.GraphPipeline
   hawk.SkipGuard
   hawk.skippable
   hawk.repeat_while
   hawk.host_step
```
