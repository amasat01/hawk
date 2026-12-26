# Glossary

hawk's own terms. For words shared across the family (manifest,
DLPack, certification row, ...) see the
[family glossary](https://amasat01.github.io/raptor/content/glossary.html).

```{glossary}
vocabulary
  The named per-sample arrays and parameters a family of kernels shares, declared once as a `Kind`; each kernel then
  reads them by name. See {doc}`hawk in your domain <vocabulary>`.

shared parameter
  A `Param` of any type: one value that every sample reads, passed as an array of its own shape. See {doc}`broadcasting`.

sample
  One row of the batch. A kernel body is written for one sample, and hawk runs it over all N samples at once, the way a
  NumPy array of shape `(N, ...)` holds N rows, `jax.vmap` maps over one batch axis, or a PyTorch batch holds N items.
  The samples are independent of each other unless the kernel says how they meet, with `hawk.sum`, `hawk.scatter` or a
  `hawk.group`. This is the one place the word is defined; other pages link here.

lane
  One sample as execution sees it: the word is used where the run is sized (`hawk.group(lanes=N)`), or where the shape a kernel
  declares for the sample axis is meant. See {term}`sample` and [Across lanes](across_lanes).

sample space
  The shape a kernel gives its flat sample axis, as an ordered list of axes.
  Memory stays flat; the shape only says how the samples are grouped.

Grid
  The parameter type that declares the sample space:
  `sample: Grid["channel", "sample":8192]`. A bare label has its extent given
  at run time (first axis only); `"sample":8192` fixes it.

fastest axis
  The last axis a sample space declares. Consecutive samples along it are
  consecutive threads or SIMD lanes.

group
  A lane count, the unit in which finished lanes are compacted away
  (`@hawk.kernel(group=32)`, default 1).

cell
  One value for the whole run, made by storing a reduction over samples
  (`total = hawk.sum(x)`) to a `Mutable` output. A vector or
  matrix cell comes back as one array per entry (`total_0`, `total_1`, ...).
  A kind may state an output per sample (`Output.named("total", broadcast=("total",))`); the sum is then repeated in
  every sample of that array instead of stored as a cell.
  `low, at = hawk.min(x, with_index=True)` (also `hawk.max`) stores the minimum and the sample that won it: the lowest sample
  among equals, a NaN never wins, and `at` is the sample count when no sample did. `at` is a real holding a whole number, exact up
  to 2**24 samples in float32 and 2**53 in float64. A minimum or maximum over samples has a derivative: `jvp` gives the tangent
  of the winning sample and `vjp` gives the adjoint to that sample alone.

Sorted
  `Sorted[Index]`: an index array whose values never decrease along the
  samples. A promise that lets hawk add each run of equal keys once.

target
  What a backend library serves: one thing `hawk.build(targets=...)` builds
  (`host`, `cuda`). Its id is what that argument takes. See
  [Add a target](contributing/add_a_target).

stage
  One launch of a kernel that reads a value reduced over samples. The read is
  a launch boundary: the kernel is built as stages, run in sequence, with the
  cell passed between them. See [Across lanes](across_lanes).

jump width
  The `jump=` of a kernel: how far from a switch a sample still pulls on a
  parameter that moves the switch (about 0.02 of the compared values' range).
  See [Gradients through branches and stops](tutorials/07_gradients_through_branches_and_stops).

extent
  How many values an array holds: one per sample, one per key (a by-key
  store), or one for the whole run (a cell).

contract
  How a sum over samples is added up: `contract="auto"` (default),
  `"compensated"` (tightest) or `"ordered"` (the same bits on every run).
  `hawk.reduce` takes `"compensated"` or `"fixed"`. Every sum is within k ULP of the
  exactly rounded sum.

array
  The role one argument plays for every sample: a per-sample input
  (`Scalar`), a shared constant (`Param`) or an output (`Mutable[...]`).

kernel kind
  A declared shared shape for a family of kernels (`KernelKind`), grown by
  ordinary Python inheritance.

function with rules
  A function declared with `@hawk.function(jvp=, vjp=)`: written once in the
  generated text and called, with derivative rules you supply.

guard
  Which masks gate a sample (`hawk.ext.Guard`): a sample runs only when
  none of the named masks, such as `terminated` or `rejected`, is set.

dispatch strategy
  How a per-sample branch between several formulas is compiled. It never
  changes what is computed.

tape
  The record of the state a stepping kernel read at each step, kept so a
  gradient can be taken backward through a whole rollout.

jvp
  Forward-mode derivative: how an output moves for a given change of the inputs.

vjp
  Reverse-mode derivative: how a change of the output maps back to the inputs.

step vjp
  The vjp of one step of a kernel that updates its arrays in place
  (`hawk.diff.step_vjp`). It reads each array's value before the step, takes
  `bar_<array>_next` (the gradient with respect to the value after the step)
  and returns `bar_<array>` (the gradient with respect to the value before it).

derived
  A kernel that hawk builds from another one, such as its `jvp`, `vjp` or
  taping twin.

compile cache
  The store of compiled kernels, one folder shared by the backend libraries. Building the same kernel again copies it
  from the cache instead of recompiling; see [Compiling](compiling).

device image
  The compiled GPU code (`DeviceImage`, PTX or SASS) hawk produces for a
  kernel; hawk launches it.

integer array
  A per-sample array of 32-bit integers, declared `Int32` (`np.int32`) or
  `UInt32` (`np.uint32`); `Param[Int32]` declares an integer parameter.
  `+ - *` wrap modulo 2^32, `//` and `%` follow Python's sign rules (a
  zero divisor gives 0), `& | ^ ~ << >>` act on the bits (a shift count
  outside `[0, 32)` gives 0, or -1 for a negative value shifted right), as
  NumPy does. An integer never mixes with a float without a cast:
  `hawk.math.floating(n)` gives the float, `hawk.math.int32(x)` /
  `hawk.math.uint32(x)` the integer (truncating toward zero, saturating at
  the type's range, NaN to 0). An integer array is never differentiated.
  `Index` is the separate index type for addresses and selectors: an `Index` array is bound as an `int32`
  column (an `int64` array whose values fit is converted; one that does not is refused) and the body computes with it in 64 bits; `Index[int64]` is the array bound as `int64`, for an extent
  past `2**31 - 1`.
```
