# Embedded C target

hawk can write a kernel as freestanding C for a build of your own: a `<name>.c` and a `<name>.h` that include nothing from hawk,
only `<math.h>`, `<stdint.h>`, `<stddef.h>` and `<stdbool.h>`. The text is serial, has no heap and no loop across samples,
and is bit-identical to the host build of the same kernel under its exact profile: it is compiled without floating-point
contraction, every fold and product follows the evaluation order of the numerics contract, and the scalar math is libm.

The target id is `embedded-c`. It is served by its own backend library (`pip install 'raptor-hawk[embedded-c]'`), installed beside the host and GPU ones; without it every runtime call
below says that no backend serves `embedded-c`. The old word `c` is refused by name. A C unit is source for your build, not something eagle loads, so a build that names no
target never makes one.

## Quickstart

```python
import hawk
from hawk import Mutable, Param, Vector
from hawk.math import norm


@hawk.kernel
def drag(state: Vector[3], rho: Param, out: Mutable[Vector[3]]):
    out = -rho * state * norm(state)


art = hawk.embedded.export(drag, "out/")
art.c_path, art.h_path, art.report_path   # drag.c, drag.h, drag.embedded.json
```

or through the build call, alone or beside the native target:

```python
hawk.build([drag], "out/", targets=("embedded-c",))
hawk.build([drag], "out/", targets=("host", "embedded-c"))
```

`export` writes three files. `targets=("embedded-c",)` writes the same three plus the build stamp, and neither a manifest nor a library;
a build beside `host` lists `host` only in its manifest. `hawk.embedded.render(drag)` gives the same texts without keeping the
files. The backend checks the source with the machine's C compiler (`-std=c99`, strict warnings as errors) and audits its text
before anything is published; a re-export writes the same bytes.

Compile the output with any C99 compiler, with contraction off:

```bash
cc -std=c99 -ffp-contract=off -O2 -c out/drag.c -o drag.o
```

The entry is `<name>_c(args, base, count, n_samples)`; it returns `HAWK_OK` (0), `HAWK_E_NULL` (1: the args or an array pointer
is null) or `HAWK_E_RANGE` (2: `0 <= base <= n_samples` or `0 <= count <= n_samples - base` failed). On an error it returns
before it touches any array.

## The interface

Every array is structure-of-arrays: component `c` of sample `i` of a vector array is `base[(c * n_samples) + i]`, a scalar
array's is `base[i]`, and the pitch is always `n_samples`, also when the call covers only the partition `[base, base + count)`.
This is the layout of a NumPy array of shape `(width, n)` in C order. A uniform is passed by value. The args struct has one field
per argument, named as the host text names it (`mut_out`, `vin_state`, `uni_rho`); the header lists them, and the report's
`interface` rows state each field's role, direction, element and shape.

## What is written

The target writes a kernel in either scalar mode (`precision="float32"`: `float` throughout, the `f`-suffixed libm, nothing promoted),
by family:

- **Elementwise arithmetic.** Array and uniform inputs (scalar and vector), constants, `+ - * /`, negation, `abs`, `sign`, `rsqrt`,
  `min`, `max`, `pow`, `atan2`, `hypot`, `copysign`, `fmod`, `fma`, the libm functions of one argument, comparisons and logic,
  `where`, `dot`, `norm`, `sum`, `vec`, `splat`, a component of a vector, `cross`, the quaternion product, conjugate, reciprocal and
  rotation, matrix products, transpose and outer products, and stores into arrays and mutables.
- **Integers.** `Int32` and `UInt32` arrays with wrapping arithmetic, floor division, remainder, bit operations, shifts and the
  saturating conversions to and from reals, as NumPy computes them.
- **Loops.** Loops with a static trip count, loops counted at run time under a stated maximum, early exits, finishing kernels (the
  mask and the finished counter) and steps.
- **Tables.** Reads of a table of run-time length or of stated axes at a per-sample index (clamped), and a scattered accumulate in
  sample order.
- **Dispatch.** `switch`, `predicated` and `auto` selection among branches, the last counting the branch each sample takes.
- **Reductions over samples.** Sums, maxima and minima: the unit writes one cell per row of 32 samples, folded pairwise, and the caller
  folds the rows.
- **Random draws.** The counter-based uniform draw, in the unit interval, as the host build computes it.
- **Guards.** A store under a mask leaves a masked sample's prior value; the field is then `inout` in the report.

A kernel that needs more is refused by name, naming the node class or the op kind, and nothing is written approximately:

| Refused | By |
|---|---|
| segmented dispatch | `carries a segmented dispatch` |
| determinant, Cholesky, eigen-decomposition | `does not write the op kind lu`, `chol`, `eigh` |
| a component read at a loop index | `does not write the op kind component_at` |
| the reverse of a loop | `does not write the node class TapeRead` |
| a loop counted at run time without a stated maximum | `no loop without a stated maximum trip count` |
| index outputs, integer uniforms | `has no argument of role mutable and element i32`, `role uniform and element int32` |

The report's `unsupported_checked` lists the kinds refused.

## Profile

`export(..., profile=EmbeddedProfile(...))` (or `options={"embedded-c.profile": ...}`) states caps and policies: `max_ops` (arithmetic and
libm operations per sample), `max_stack_bytes` (the bytes of the body's locals, an upper bound of the frame), `max_trips` (loop
trips per sample, nested loops multiplied), `fp_domain="refuse"` (refuse a division or libm call whose operand is not proven in
its domain; a sum of squares is not yet proven in its domain, so it is refused too), `index_policy`, `require_cppcheck` and `c_std`. A cap the unit exceeds is refused by name (`budget.ops`,
`budget.stack`, `budget.trips`, `fp.domain`). The unit has no heap and no recursion, and the check compile runs under both C99 and C11.
`require_cppcheck=True` is refused by name where cppcheck is not on the machine, with the way out. The cache's `stats` count the
kept headers (`c_headers`) and `reset` removes them.

## The report

`<name>.embedded.json` keeps the keys of the earlier embedded report, in its order: the kernel, generator, digests, scalar mode,
profile, interface, budgets by class (`ops`, `static_bytes`, loops), indices, the floating-point domain sites, the equality sites,
the libm functions called, helpers and core (none: the unit is self-contained), the deviations, the refused features, the audit
(its hits, none for a written unit) and the C99 and C11 compile checks the backend ran.
