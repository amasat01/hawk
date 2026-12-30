# Run several built graphs as one, and choose which run

A graph you built replays as one unit. `hawk.GraphComposer` takes a set of such graphs and launches them together, with a routing
that says which of them run in this replay, and a history of which did.

```python
import numpy as np

import hawk
from hawk import Mutable, Scalar


@hawk.kernel
def twice(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0


@hawk.kernel
def shift(x: Scalar, y: Mutable[Scalar]):
    y = x + 3.0


x = np.linspace(0.5, 2.5, 17)
out_a, out_b = np.zeros(17), np.zeros(17)
bound = hawk.deploy(twice).bind(x=x, y=out_a)
graph_a = hawk.Graph().add(bound, name="a").build()
graph_b = hawk.Graph().add(hawk.deploy(shift).bind(x=x, y=out_b), name="b").build()

composer = hawk.GraphComposer([1, 1])          # one entry per member; None means all active
composer.register(graph_a, name="a")
composer.register(graph_b, name="b")
composer.build()

composer.set_routing([1, 0])                   # only `a` runs from now on
composer.launch()
composer.synchronize()
composer.fired_history()                       # [frozenset({0})]
```

A member is a built `hawk.Graph`. Registration order gives the index; registering after `build()`, the same member twice or a name
twice is refused. `set_routing` takes one truthy or falsy entry per member and changes nothing that was recorded.

## Two modes

`mode="sequenced"` (the default) keeps each member its own replay: a launch runs the active members one after the other in
registration order. A built sequenced composer is itself a member of another sequenced composer, to any depth, and the outer
routing gates the inner one as a whole.

`mode="conditional"` records the members once into one graph, each under an `if` on its own cell of `flags`, an `int32` or `uint32`
array of one cell per member that you own. The cell is read at every replay, so a kernel of an earlier member may write it, and
`set_routing` is a write into it. Members may also be bound plans.

```python
flags = hawk.asarray(np.ones(2, dtype=np.uint32))
composer = hawk.GraphComposer(flags, mode="conditional")
```

The modes `"enabled"` and `"rebuild"` do not exist: a routing change never needs a new recording, and `mode="conditional"` serves
the cases they were for. A composer is a member only of a sequenced composer, and only a sequenced one.

## Switching one launch of a graph

Inside one graph, a named launch can be switched off for the replays that follow, with no new recording:

```python
graph = hawk.Graph()
graph.add(bound, name="a")
graph.build()
graph.is_member_toggleable("a")
graph.set_member_enabled("a", False)
graph.member_nodes("a")                        # the node indices of the launch, as in graph.node_labels()
```

Where one launch must run before the others, add a host step ahead of it (see [your own Python step](howto_host_step)); where one
replay must wait for another stream, record a `hawk.Event` there and `wait()` for it inside a `hawk.Stream` before `launch()`.
Launches of a `with graph.parallel()` region run side by side.
