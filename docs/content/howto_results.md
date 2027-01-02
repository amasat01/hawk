# Results, history and direct calls

## Keep the state at every step

`hawk.simulate(model, ..., max_steps=N, history=True)` keeps it: `res.history["x"]` has `N + 1` rows (the initial state, then after each step), and `history=k` keeps every k-th step (`N // k + 1` rows). A sample that finished repeats its final state. The final state is the same as without `history`. It runs one launch per step, so the kernel must advance one step per launch, and the rows take `rows * n * arrays` of memory.

## Direct calls and bound arrays

- `hawk.to_numpy(result)` turns the result of a direct kernel call, of `run` or of `simulate` into NumPy arrays: one array, or a whole result (a mapping, a tuple or list, a result object, nested), each array converted and everything else left as it is.
- A number or 0-d value for a per-sample `Scalar` beside a batch is that value on every sample. A `Param` takes a number or 0-d array; an array for it is refused by name.
- A kernel parameter declared `Param[Matrix[2, 2]]` (or `Vector`, `Table`) is one value shared by every sample. `run`, `bind` and a direct call take it in its own shape and refuse another by name.
- An `Index` array has the width the kernel declares (`int32` unless `Index[int64]`). `bind` and `rebind` refuse another width by name and say which to pass; `run` converts on each call.
- Opaque notes a kernel's author put on an array (`hawk.Meta`) are on the loaded kernel as `plane_meta`, by array name.

## Failures

A device out-of-memory error says which kernel needed what: the largest local memory per thread among the graph's kernels, and the GPU's free and total memory at the moment of failure.

