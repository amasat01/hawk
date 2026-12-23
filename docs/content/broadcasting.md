# Broadcasting and the run-time first axis

A kernel's samples have a shape, declared with a `Grid` parameter: `sample: Grid["channel", "sample":8192]`. Two rules decide how arrays of other shapes meet that shape.

## Broadcasting

A per-sample input you only read may be given broadcast, as in NumPy: a scalar, an array with axes of size 1, or one with fewer axes, lined up from the last axis. hawk binds your array as it is, without copying it, and compiles the kernel to read it along only the axes it varies along. The gradient of such an input comes back in its own shape. A per-sample `Matrix[R, C]` broadcasts too: one matrix for every sample, or one per index along the axes it varies along (`(R, C, 64, 1, 1)`). Its gradient is summed the same way. Arrays a kernel writes, and the `terminated` mask, keep the exact sample shape.

The same holds for a deployed kernel: `hawk.deploy(k)(...)` (which is what `k(...)` calls) and `.bind` take the broadcast shape, and build the kernel for that shape once, the first time the shape is bound (the build is cached on disk, with the options the plan was deployed with). A bound array is rebound with any shape of the same kind, or with the compact buffer it holds; another kind is refused by name and needs a new bind. A Python number binds by value; an array that varies along no axis binds as one cell of your own memory, which you can update in place, rebind and differentiate. Through a recorded graph the gradient of a Python number is a 0-d array, its sum over every sample that reads it. A plan made from a loaded artifact (`hawk.plan(hawk.load(...))`) has no source to rebuild, so it refuses a broadcast shape by name.

## One value for every sample: `Param`

`Param` in front of a type makes it one value that all samples share; the bare type is one value per sample. `Param` alone is a number passed by value. `Param[Vector[6]]`, `Param[Matrix[2, 2]]` and `Param[Table["row":R, "col":C]]` are passed as an array of their own shape (`(6,)`, `(2, 2)`, `(R, C)`; any other shape is refused by name) and read as `p[j]`, `p[i, j]` or `t.at(row=i, col=j)`, or whole (`A @ x`). A cell is read from memory where you index it, so a `Param[Vector[512]]` indexed in a loop is never copied into registers. Integer or tagged vectors, and rank above 2, are refused: pass separate `Scalar`/`Int32` `Param`s, or a `Table`.

```python
@hawk.kernel
def rotate(x: Vector[2], A: Param[Matrix[2, 2]], y: Mutable[Vector[2]]):
    y = A @ x                      # one A for every sample

rotate(x, np.array([[1.0, 2.0], [3.0, 4.0]]))
```

The gradient of a shared value is summed over the samples and comes back as a flat array of its cells (`bar_A`).

## The run-time first axis

A bare label (`Grid["channel", ...]`, `Mutable["node"]`, `Table["elem", "c":3]`) is an extent given when you run, and only the first axis may be bare. Give it as `node=N` or by passing an array of that length; one build serves every size. A label that a `Grid` axis shares takes the sample extent. `"sample":8192` fixes an axis at build time instead.

The fastest axis is the last one declared: consecutive lanes along it are consecutive threads or SIMD lanes.

## A list of samples

A launch need not cover the whole sample space. `Kind(..., samples=IndexSet())` runs the samples in a map you pass, and the extent you give (`node=N`, `pair=P`) is the size of the dense space the map points into. See [Run only the samples you list](howto_index_set).

See {doc}`Your own vocabulary <vocabulary>` for the same words in context, the [glossary](glossary) for one-line definitions, and [Heat diffusion](vocabulary/09_heat_diffusion) for a two-axis grid.
