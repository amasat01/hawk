# Your own vocabulary

Teach hawk the objects of your field once: a spacecraft state, a portfolio, a
reaction network. Every kernel you write then speaks those terms, compiles for
CPU and GPU, and differentiates.

The mechanism is a **vocabulary**: the named per-sample arrays and parameters a
family of kernels shares. Here is the same small kernel, one step of a body
falling toward a central mass, written twice.

With raw arrays, every kernel repeats every name:

```python
import hawk
from hawk import Mutable, Scalar, Param


@hawk.kernel
def kick(x: Scalar, y: Scalar, vx: Scalar, vy: Scalar, dt: Param, mu: Param,
         x_next: Mutable[Scalar], y_next: Mutable[Scalar],
         vx_next: Mutable[Scalar], vy_next: Mutable[Scalar]):
    d3 = (x * x + y * y) ** 1.5
    vx_next = vx - dt * mu * x / d3
    vy_next = vy - dt * mu * y / d3
    x_next = x + dt * vx_next
    y_next = y + dt * vy_next
```

With a vocabulary, the state is declared once and the kernel reads like the
physics:

```python
import hawk
from hawk import Mutable, Param, Vector
from hawk.ext import DATA_ONLY, KernelKind
from hawk.math import norm


class TwoBody(KernelKind, slug="two_body"):
    r: Vector[2]
    v: Vector[2]
    dt: Param
    mu: Param
    guard = DATA_ONLY


@TwoBody
def kick(r, v, dt, mu, r_next: Mutable[Vector[2]], v_next: Mutable[Vector[2]]):
    v_next = v - dt * mu * r / norm(r) ** 3
    r_next = r + dt * v_next
```

Both build with `hawk.build` and give the same numbers. The vocabulary version
is the one you extend, share across models, and give derivatives to.

```{toctree}
:maxdepth: 1

vocabulary/01_a_family_of_kernels
vocabulary/02_extend_by_inheritance
vocabulary/04_capstone
```

The three notebooks go in order; the two on derivatives, [your own derivative](vocabulary/03_your_own_derivative) and [tapes and stop rules](vocabulary/05_tapes_and_events), are under Derivatives in the tutorials. The worked cases, one per field, are on the [Domains](domains) pages;
[Orbits](vocabulary/06_orbits) is a good first one.

## Words for samples and targets

Declaring the shape of your samples brings a few more words; the [glossary](glossary) has each in a line.

- A **sample** is one work item, and the body of a kernel is one sample's code.
- The **sample space** is the shape a kernel gives its samples. You declare it with a **`Grid`** parameter,
  `sample: Grid["channel", "sample":8192]`. The **fastest axis** is the last one declared: consecutive samples
  along it are consecutive threads or SIMD lanes. A per-sample input you only read may be given **broadcast**,
  as in NumPy: a scalar, an array with axes of size 1, or one with fewer axes, lined up from the last axis.
  hawk binds your array as it is, without copying it, and compiles the kernel to read it along only the axes
  it varies along. The gradient of such an input comes back in its own shape. Arrays a kernel writes, and the
  `terminated` mask, keep the exact sample shape.
- **`u.at(row=r, col=c, edge="clamp")`** reads a per-sample input `u` at another sample of the `Grid`: name every axis, and `edge` (`"clamp"`, the default, `"wrap"` or `"zero"`) is what a coordinate outside its axis reads. **`u.near(col=1)`** is the short form: this sample's coordinates moved by the integer offsets on the axes you name (an axis you leave out keeps this sample's coordinate). `u.at(i)` reads at a flat sample index, which the same `edge` rules bring into the launch. Only an input that existed before the launch can be read at another sample.
- **`table.sample(x, y, ...)`** reads a `Table` at real coordinates in index units, one per axis (one to three): `filter="linear"` (the default) weighs the corners of the cell the point is in, `"nearest"` reads the element at `floor(x + 0.5)`; `edge="clamp"` (the default), `"wrap"` or `"zero"` is what a read past an axis gives. A whole coordinate is exactly the stored element.
- A **bare label** (`Grid["channel", ...]`, `Mutable["node"]`, `Table["elem", "c":3]`) is an extent given when
  you run, and only the first axis may be bare. Give it as `node=N` or by passing an array of that length; one
  build serves every size. A label that a `Grid` axis shares takes the sample extent.
- The **pairs of N items** (`i < j`, no sample for `i >= j`) are `sample: Grid["pair"]` and `i, j = hawk.math.pair_index()`,
  run as `pair=N * (N - 1) // 2`. Sample `k` is the pair with `k = j * (j - 1) / 2 + i`, so `j` is the slow index and
  neighbouring samples read neighbouring `i`. The index is exact in 64-bit integers on every target (`float32` builds: every
  `k < 2**31`; `float64`: every `k < 2**53`). Items live in a `Table["node"]` read as `x.at(i)` and `x.at(j)`; the outputs
  are one value per pair, a keyed `+=` gives a row sum (`hawk.scatter(rs)[j] += t`) and `|=` an adjacency bit mask:

  ```python
  import hawk
  from hawk import Grid, Mutable, Table, UInt32


  @hawk.kernel
  def near(sample: Grid["pair"], x: Table["node"], mask: Mutable[UInt32]):
      i, j = hawk.math.pair_index()
      bit = hawk.math.where(x.at(i) * x.at(j) > 0.5, hawk.math.uint32(1) << hawk.math.uint32(j & 31), hawk.math.uint32(0))
      hawk.scatter(mask)[i * 4 + (j >> 5)] |= bit      # 4 words of 32 bits per row: up to 128 items
  ```
- A keyed **fold** other than a sum is a method of the same object: `hawk.scatter(y)[k].min(v)`, `.max(v)`, `.and_(bits)`
  and `.xor(bits)` combine every sample's value with the array's start value in any order. `hawk.scatter(y, conflict="any")[k] = v`
  lets samples share a key (some sample's value wins). `old = hawk.scatter(y)[k].exchange(v)`, `.compare_exchange(expected, v)` and
  `.add(v, old=True)` return what the cell held, in the order the samples arrived. None of them has a derivative.
  `hawk.scatter(y, contract="ordered")[k].min(v)` (or `.max(v)`, scalar arrays) fixes which sample wins each element: the lowest sample
  among those whose value equals the finished element. The array is the one the unordered fold gives; the winners are made with
  the run (`<y>_winner`, unsigned, all ones where no sample wrote) and `plan.bind(...).winner("y")` reads them after a launch as that
  array (`uint32`, or `uint64` in a kernel stating `index_width=64`), every bit set, `hawk.no_winner(w.dtype)`, for none. A NaN element has no winner, and `+0.0` and `-0.0` tie. Such a fold has a derivative: `jvp`
  gives an element the tangent of its winning sample and `vjp` gives the element's adjoint to that sample alone; bind the primal's
  `plan.winner("y")` to the derivative kernel as `y_winner`. Without `contract="ordered"` the derivative is refused by name.
- **`slot = hawk.append(out, value=v, when=cond)`** adds `v` to the list `out` (an array declared with one axis, whose extent is
  its capacity) for each sample whose `when` holds, in no promised order, and gives the sample's place as an integer (`-1` when it
  asked for none). The run counts the samples that asked in a one-element array made with it: `plan.bind(...).count("out")` after
  a launch. More samples than the capacity is not an error: the values past it are dropped and the count says how many asked.
  `jvp` stores the tangent at the place of its value. `vjp` reads the adjoint of the list at the place each sample took, which only the primal run knows: store the slot in an integer array (`place = slot` with `place: Mutable[Int32]`) and bind that array, as the primal run left it, to the reverse kernel; a kernel that stores no slot is refused by name.
- An **index set** (`Kind("screen", samples=IndexSet())`) runs a list of samples you built: launch sample `t` runs sample
  `map[t]`, with the map and its count bound as `active_map` and `active_count`. `hawk.sample_position()` is `t`
  where `hawk.math.sample_index()` is `map[t]`. See [Run only the samples you list](howto_index_set).
- A **run-time trip count** is `for k in range(n, max=K)` with `n` an `Index` per sample: `n` iterations, held to
  `[0, K]`, never unrolled. Without `max=` `jvp` works and `vjp` is refused.
- **compact_by** is the sample count in which finished samples are compacted away (`@hawk.kernel(compact_by=32)`).
- A **contract** says how a sum over samples is added up: `"auto"`, `"compensated"` or `"ordered"`.
  See [Across samples](across_lanes).
- `Sorted[Index]` is an index array whose values never decrease. It lets hawk add each run of equal keys once.
- A **target** is what a backend library serves, one thing `hawk.build(targets=...)` builds (`cuda`, `host`).
  [Add a target](contributing/add_a_target) shows what hawk needs to find one.

`Table` (a shared read-only array) and `Param` (one value for the run) are the names a kernel declares them by.

## Notes on an array

`Annotated[Vector[3], hawk.Meta(unit="km")]` attaches notes to an array. hawk never reads them: they are written to the description as `plane_meta`, by array name, and a program that loads the kernel through `hawk.load` gets them back as `plane_meta` on the loaded kernel. Values must be JSON.

## Conditions

A comparison is a bool. Combine bools with `&`, `|`, `^`, `~` or with `and`, `or`, `not` (every side is evaluated: a kernel
body has no short circuit), and parenthesise each comparison around `&` and `|`: `x >= 0 & x <= 3` parses as
`x >= (0 & x) <= 3`, so write `(x >= 0) & (x <= 3)`. Arithmetic on a bool (`+ - * / **`, unary `-`, `abs`, `min`, `max`) is
refused: use `hawk.math.where(cond, x, 0.0)` for a number.
