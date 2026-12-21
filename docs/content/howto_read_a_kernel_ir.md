# Read what a kernel traced

A traced kernel holds its body as a graph of operations. `kernel.ir` shows it as text, so you can check what the
tracer made of your Python: which branch became a `where`, where a loop breaks, what a function call holds.

## Print it

```python
import hawk
from hawk import Mutable, Param, Scalar


@hawk.kernel
def head_break(x: Scalar, lim: Param, y: Mutable[Scalar]):
    s = x
    for _k in range(8):
        if s * 1.2 > lim:
            break
        s = s * 1.2
    y = s


print(head_break.ir)
```

```text
kernel head_break, shapes per sample, types as traced (before a build's precision=)
    x: array float64
    lim: Param float64
    %9 = for _k in range(0, 8) with s = x:
        %5: float64 = s * 1.2
        %6: bool = %5 > lim
        if %6:
            break
        %8: float64 = s * 1.2
        s = %8
    %10: float64 = %9.s
    y = %10                                  # Mutable
```

How to read it:

- The inputs come first, one line per array, with the word you declared it with (`array` for a per-sample input,
  `Param`, `Table`, `Index`) and its type. Shapes are per sample: `float64[3]` is a `Vector[3]`.
- Every other line is one value, `%k`. A type is printed when it differs from the line above in the same block.
  Index integers print `index32` (or `index64` for a kernel with `index_width=64`).
- A loop is a block: `for <index> in range(...) with <carried names> = <their first values>:`. The carried values are
  updated at the end of the body; `%9.s` is the value of `s` after the loop.
- A line `y = ...  # Mutable` stores an output.
- Calls print as you write them: `where(...)`, `minimum(...)`, `hawk.sum(x, over='b')`, `g.sum(x)` inside
  `with hawk.group(lanes=8) as g:`, and a function you declared with `hawk.function` is a `def` block, then
  `drag(v, rho)` where it is called.
- An option the line does not show in the call follows a `;`: `acc[%2] += %3; summation='compensated'`.
- An operation that has no call of its own in hawk prints under the name the IR gives it, for example
  `Op.chol(a)` for the factor `hawk.math.cholesky` makes, or `Op.component(a, literal=(0, 0))` for `a[0, 0]` of a
  matrix. A vector's component prints as you write it, `v[0]`.

The types are the ones the kernel was traced with. A build with `precision="float32"` or `"emulated"` converts them
when it compiles; `kernel.ir` still shows the traced types, as its first line says.

A chain prints its composed body; its first line names the stages, and `chain.members[i].ir` shows each one.

## The exact text

`kernel.ir.as_text()` is the exact text of the same graph: the text a build hands the backend, one line per node with
every field. Its first line names the format and its version (`raptor.ir.dump/2`); `%k` in the printed form is the
node on line `k` of the exact text, counted from 0 after that first line.

Use the exact text to record or compare a body. The printed form is for reading: it may change in any release, so do
not parse it or compare it in a test. To tell whether two kernels trace the same body, compare `kernel.body_digest`.

## What has no `ir`

A kernel loaded back with `hawk.load` holds only the built library, not the traced graph, so it has no `ir`: print
the kernel before you build and export it. A `hawk.Graph` shows its own text with `print(graph)`.
