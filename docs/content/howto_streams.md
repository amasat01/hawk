# Put hawk's work on your stream

With nothing set, hawk issues its GPU work on the legacy default stream. `hawk.Stream` puts it on yours for the length of a `with` block. This is how hawk's work lands beside a framework's own work, on the stream you choose.

```python
import cupy as cp
import hawk
s = cp.cuda.Stream(non_blocking=True)
with hawk.Stream(s):
    graph.launch()          # hawk's launches inside the block run on s
```

`s` can be a raw integer handle, an object with `__cuda_stream__`, a PyTorch or Warp stream (`.cuda_stream`), or a CuPy stream (`.ptr`). Anything else raises `HawkError`. The handle is translated once, at the block's edge.

## Not inside a capture

Nothing hawk queues is launched while a stream capture is open, whatever stream a `hawk.Stream` block names: the call is
refused by name, because its work would run outside the capture or end it. Capture your own work and hand the graph to hawk, as one node of a
hawk graph:

```python
graph = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(graph):
    b = my_work(a)          # your own launches
g.add(subgraph=graph, reads={"a": a}, writes={"b": b})
```

A Warp `wp.Graph`, or any object whose `raw_cuda_graph()` returns the driver graph handle, goes in the same way. A CuPy stream
capture is refused like the others while it is open.

The other way round, a graph hawk built goes into a capture of a runtime of yours through `g.driver_graph()`; see
[the graph model](/content/graphs/graph_model).

## Rules

- Scopes nest; the innermost one wins. They unwind on an exception.
- The stack is per thread: another thread starts with no scope.

For streams next to PyTorch, CuPy or Warp, see [Use hawk with NumPy and CuPy](/content/bridges/use_hawk_with_cupy_numpy).
