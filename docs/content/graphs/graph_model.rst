The graph model
===============

.. contents:: On this page
   :local:
   :depth: 2

A real step is rarely one kernel. It is a propagation, then a diagnostic,
then maybe a branch that only some runs take, and two pieces of work that
have nothing to do with each other and could happen at the same time.
:class:`hawk.Graph` is where you write that down once and let hawk run it:
as a captured CUDA graph on the GPU, or as an ordered run of host launches
on the CPU. Same object, same calls, either way.

You add *nodes*. You never draw the *edges* between them: hawk reads which
arrays each node touches and works the ordering out for itself. That is the
one idea to carry through the page.

.. note::

   New to the pieces? :doc:`/content/graphs/tutorial_graph_model` builds everything below
   step by step. :class:`~hawk.GraphPipeline` is unchanged: it is still
   the right tool when you want to record your own steps by hand.

Write the graph as a function
-----------------------------

The shortest way to a graph is a function that calls your kernels. Decorate
it with ``@hawk.Graph.builder``, make an :class:`hawk.Graph` inside it, and
declare what comes out with ``g.result``:

.. code-block:: python

   import numpy as np
   import hawk
   import hawk
   from hawk import Param, Scalar


   @hawk.kernel
   def scale(x: Scalar, a: Param, b: Param) -> Scalar:
       return a * x + b


   @hawk.kernel
   def square(v: Scalar) -> Scalar:
       return v * v


   @hawk.Graph.builder
   def chain(x):
       g = hawk.Graph()
       g.result = square(scale(x, 2.0, 1.0))
       return g


   g = chain(np.arange(4.0))      # build: records the graph, runs nothing
   print(g())                     # run: (2x + 1)**2

.. code-block:: text

   [ 1.  9. 25. 49.]

Calling the builder on arrays builds the graph; calling the graph runs it and
returns ``result``. The arrays decide the backend (a host array is the CPU, a CUDA array is a
CUDA graph), and hawk works the edges out from which kernel reads what, as
below. Everything in the rest of this section is the same function with more
in it.

**New arrays, same graph.** ``bind`` swaps the arrays by the builder's
parameter names, in place: no copy and no rebuild. The shape and dtype must stay;
otherwise call the builder again. ``g(n)`` replays ``n`` times and returns the
result after the last.

.. code-block:: python

   g.bind(x=np.arange(4.0) + 1.0)
   print(g())
   print(g(10))

.. code-block:: text

   [ 9. 25. 49. 81.]
   [ 9. 25. 49. 81.]

**Branches that run at the same time.** ``g.parallel()`` opens a fork,
``p.branch()`` a branch, and leaving the ``with`` joins. A branch that needs
what another branch wrote says so with ``wait``, naming the array:

.. code-block:: python

   @hawk.Graph.builder
   def forked(x):
       g = hawk.Graph()
       a = dbl(x)
       with g.parallel() as p:
           with p.branch() as b:          # branch b: two nodes
               l = inc(a)
               l2 = dbl(l)
           with p.branch() as w:          # branch w starts once `l` is written
               w.wait(l)
               r = add(l, a)
       g.result = (l2, r)                 # after the join
       return g

(``inc``, ``dbl`` and ``add`` are one-line kernels like ``square``.) Two
branches that touch one array, one of them writing it, are refused unless one
waits for the other.

**Control flow on the device.** A 1-cell ``uint32`` array is a device
condition. ``if``, ``elif``, ``else``, ``while``, ``for`` with ``break`` and
``match`` on it become conditional nodes inside the one graph, read at every
replay. Plain Python values are decided once, at build, and a Python ``for``
is unrolled.

.. code-block:: python

   @hawk.Graph.builder
   def pick(x, flag, which):
       g = hawk.Graph()
       if flag:
           x = dbl(x)
       elif which:
           x = inc(x)
       else:
           x = add(x, x)
       g.result = x
       return g

   @hawk.Graph.builder
   def settle(x, flag):
       g = hawk.Graph()
       for _ in range(50):                # capped: at most 50 turns
           if not flag: break             # leave when the cell reads 0
           x = dbl(x)
           below(x, 100.0, flag)          # a kernel rewrites the cell
       g.result = x
       return g

Here ``below`` is a kernel that writes the guard through a ``Mutable[UInt32]``
(``flag = hm.uint32(hawk.sum(s < lim))``). Cap a loop with
``range(N)``: a bare ``while cell:`` works, but a body that never clears its
cell never returns, so hawk warns once. ``match`` on a cell takes literal
cases and ``_``:

.. code-block:: python

   @hawk.Graph.builder
   def chooser(x, sel):
       g = hawk.Graph()
       match sel:
           case 0:
               x = dbl(x)
           case 2:
               x = inc(x)
           case _:
               x = square(x)
       g.result = x
       return g

With ``pick(x, cell, which)``, setting ``cell[0] = 0`` and calling
``g()`` again takes the next arm with no rebuild.

**Keep an array: ``buffer=``.** A kernel's result is a temporary. Pass
``buffer=True`` to a kernel call and hawk keeps the array (or
``buffer=my_array`` to use yours). It stays readable after a run and becomes a
name a gradient can use.

**Gradients name what enters and leaves.** Build with ``record=True`` and
reverse. Seeds and ``wrt`` are always explicit: the seed is ``"result"`` (or
``"result.key"`` for a dict) an array a kernel wrote through a ``Mutable``, or a ``buffer=`` array;
``wrt`` names builder arguments or a top-level ``buffer=`` array (one made inside a loop or branch is not a key).

.. code-block:: python

   @hawk.Graph.builder
   def fit(x, record=False):
       g = hawk.Graph(record=record)
       a = scale(x, 2.0, 1.0, buffer=True)   # a name the gradient can use
       g.result = square(a)
       return g

   gr = fit(np.arange(4.0), record=True)
   gr()
   grads = hawk.reverse(gr.record, {"result": np.ones(4)}, wrt=("x", "a"))
   print(grads["x"], grads["a"])

.. code-block:: text

   [ 4. 12. 20. 28.] [ 2.  6. 10. 14.]

A recorded graph runs with ``g()`` or ``launch()``, not ``enqueue``. Inside a
recorded loop, keep the body to kernels and cap the loop; the limits are listed
in :doc:`/content/graphs/tutorial_gradients_through_a_graph`.

**Blocks.** A function with a parameter annotated ``hawk.Graph`` appends to
the graph it is given instead of making one, so builders can share pieces:

.. code-block:: python

   @hawk.Graph.builder
   def twice(g: hawk.Graph, v):
       return dbl(dbl(v))

Call it as ``twice(g, v)`` with the handle of the scope you are in (the
branch handle inside a branch). A block may also extend a hand-made graph,
which is the light way to give ``add`` and ``build`` code ``if`` and ``while``:

.. code-block:: python

   import hawk

   x, y = np.arange(4.0), np.zeros(4)
   @hawk.host_step
   def shift(x, y: hawk.Mutable):
       np.add(x, 1.0, out=y)

   h = hawk.Graph()
   h.add(shift(x=x, y=y), name="shift")
   z = twice(h, y)               # two nodes, after `shift`
   h.build().launch()
   print(z)

.. code-block:: text

   [ 4.  8. 12. 16.]

A hand-made graph has no ``bind`` and no builder names; the next section is
that path in full.

When you need more: ``add`` and ``build``
-----------------------------------------

Everything above is built on the calls below, and they stay when you want
control of each node: plan launches you bound yourself, your own code as an
``host_step`` node, an explicit ``g.parallel()``.

Your first hand-made graph
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   import numpy as np
   import hawk

   @hawk.host_step
   def double(x, y: hawk.Mutable):
       np.multiply(x, 2.0, out=y)

   @hawk.host_step
   def shift(y, z: hawk.Mutable):
       np.add(y, 1.0, out=z)

   x, y, z = np.zeros(8), np.zeros(8), np.zeros(8)

   g = hawk.Graph()
   g.add(double(x=x, y=y), name="double")
   g.add(shift(y=y, z=z), name="shift")
   g.build()
   g.launch()

``add`` takes a node; a plan launch is added with ``add(bound_plan)``
(a :class:`~hawk.runtime.BoundPlan` from ``plan.bind(...)``). ``build()``
looks at where the arrays live (host memory means the CPU, a CUDA array means the GPU),
derives the edges, refuses anything unsafe and lowers the graph.
``launch()`` runs it, ``launch(n)`` runs it ``n`` times. Every method returns
the graph, so a build reads as one chain.

Nodes
-----

Plan launches
^^^^^^^^^^^^^

``Graph.add(bound, name=...)`` appends one :class:`~hawk.runtime.BoundPlan`.
Its arrays are the arrays you bound it over, and each array's role in the
kernel (read, write, or both) tells hawk how the node touches it. An array
that would have to be *copied* before the launch (a non-contiguous or
sample-major array) is refused: a graph needs to see the very array you
hold, so pass a contiguous one.

To start a new epoch or replay with an empty sink, call
``bound.clear("acc")`` rather than zeroing ``acc`` yourself: it also zeroes
the compensation array hawk keeps for a keyed sum, which you cannot reach.
Call it between launches or replays, not inside a captured graph.

``Graph.add(bound, grad=False)`` marks the launch as not differentiated, for
a node such as a controller that writes a step size. A recorded run and
:func:`hawk.reverse` skip it: it needs no vjp, nothing it reads is
saved, and no gradient goes back through its outputs. A differentiated node
may read what it writes only through a one-cell parameter array; any other
array is refused by name when the graph is built with ``record=True``.

A loop body holds as many steps as you write in it, an ``if`` among them: a
loop can hold a step, a guarded check and a controller. A loop inside a loop is
refused. A reverse skips a loop
whose parts are all ``grad=False`` (build them with
``hawk.host_step(..., grad=False)``); a loop with a differentiated part is
refused by name when it is reversed, so mark the controller ``grad=False`` or
place the differentiated part outside the loop.

Fork and join
^^^^^^^^^^^^^

``with g.parallel() as p:`` is a stage: each ``with p.branch() as b:`` opens a
branch the branches may run at the same time, and the next node waits for all of
them when the ``with`` ends. A branch is the steps you add to its handle ``b``,
run in order inside the branch.

.. code-block:: python

   with g.parallel() as p:
       with p.branch() as b:
           b.add(left_plan, name="left")
       with p.branch() as b:
           b.add(right_plan, name="right")

On the GPU the branches are captured as siblings, so the device can
overlap them. On the CPU they run one after another in add order, and the
result is the same, because branches that could race are refused (below).

Conditionals
^^^^^^^^^^^^

A conditional is written in a builder (``@hawk.Graph.builder``) the way you
write it in Python: ``if``, ``elif`` and ``else`` on a one-element ``int32`` or
``uint32`` array take one arm at each replay, and ``while`` on such an array, or
``for _ in range(cap)`` opening with ``if not c: break``, repeats its body up to
the cap, with ``break`` and ``continue`` allowed. The array is read at every
replay, so writing it between replays changes the decision with no re-record.

.. code-block:: python

   @hawk.Graph.builder
   def refine_while_flagged(g: hawk.Graph, flag, x):
       if flag:
           refine(x)

A step you made by hand goes in the body with ``g.add(step)``; a call of a
kernel in the body is recorded as a step. Any other condition is a Python
value, decided once when the graph is built.

Reductions
^^^^^^^^^^

``hawk.reduce(x, "sum")`` is a node that adds up (or takes the ``"max"`` or
``"min"`` of, or the ``"all"`` or ``"any"`` of) the samples of an array: an array
of shape ``(columns, n)`` gives one value per column. Inside a builder it is
recorded and returns the result array, which ``out=`` replaces by your own. It
reads ``x`` and writes the result, so a node that produced ``x`` is ordered
before it and a node that reads the result after it, with nothing for you to
declare. A floating-point ``"sum"`` always adds in the same fixed order, so
the answer does not change with the number of CPU threads and the CPU and the
GPU agree bit for bit; ``contract=`` chooses ``"compensated"`` (the default) or
``"fixed"``, and :doc:`/content/determinism` has the details.

.. code-block:: python

   @hawk.Graph.builder
   def build(energy) -> hawk.Graph:
       g = hawk.Graph()
       g.total = hawk.reduce(energy, "sum")
       return g


.. _graph-model-tiers:

Your own code in the graph
^^^^^^^^^^^^^^^^^^^^^^^^^^

Code of your own sits in a graph in three ways. ``hawk.host_step`` runs YOUR PYTHON where a launch would run, between two
captures with a sync. A graph another library captured (a Warp ``wp.Graph``, a torch ``CUDAGraph``) runs as one node inside
hawk's own capture, with no host step, through ``g.add(subgraph=...)``. A graph hawk built goes in by the same call, and runs
its own steps again where it stands. The next two sections give the first and the others.

``hawk.host_step`` wraps a function that takes arrays: a cupy elementwise
kernel, a torch op, a host closure. An argument annotated ``hawk.Mutable`` may
be written; an unmarked one is read-only. Calling the step with arrays binds it,
and ``g.add(step(x=x, y=y))`` records it next to the kernels. *The arrays you
bind are the declaration*: hawk works out the edges from them, and the conflict
check covers them. :doc:`/content/howto_host_step` has the whole interface,
including how to give a step a gradient with ``HostStep.reverse``.

The library runs the step where a launch would run, in the order the graph
records, and hands it the memory of the arrays it was bound to. ``g.schedule``
names each stage, and ``print(g)`` tags a step node ``[host]``. A step is
captured with the graph and replayed with it, also inside groups, conditionals
and ``until_done`` steps. ``hawk.frameworks.jax.node(fn, reads=..., writes=...)``
builds the same kind of node for a JAX function.

**Once per step of a stepping loop.** ``hawk.until_done([model, plan], ...)``
runs a bound ``host_step`` in list order once per step, over the whole batch.
The plan takes one step per launch (``steps=1``); the node must never write a
finished sample (pass ``terminated=`` and read it).

**Gradients through your code.** ``hawk.reverse`` runs the function given to
``HostStep.reverse`` in place of the node; your model's own parameter gradients
are yours to accumulate.

**Weights.** Bind a ``Table`` array to ``hawk.import_buffer(param)``: one
zero-copy buffer, so the optimizer's in-place step is the refresh. Update
weights after ``launch()`` returns (or ``synchronize()`` first), never between
launches that are still running. A launch after ``param.data = ...`` is
refused by name: bind the tensor the optimizer updates.

.. _graph-model-subgraph:

A graph in the graph
^^^^^^^^^^^^^^^^^^^^

``g.add(subgraph=...)`` runs a graph where it stands. It takes two kinds of graph, and the same call works on a graph, on a
branch handle (``b.add(subgraph=...)``) and inside a builder, in an ``if``, ``while``, ``for`` or ``match`` arm or a branch,
where the line stands.

**A graph hawk built.** ``g.add(inner)`` and ``g.add(subgraph=inner)`` of a built ``hawk.Graph`` mean the same: its launches are
recorded again where it stands, so they stay visible, reversible, race-checked and switchable by member. It states its own
arrays and its own reverse, so ``subgraph=inner`` takes no ``reads=``, ``writes=``, ``vjp=`` or buffer keywords. A graph that is
not built yet is refused.

**A graph another library captured.** A Warp ``wp.Graph``, a torch ``CUDAGraph`` made with ``keep_graph=True``, or any object
whose ``raw_cuda_graph()`` returns its driver graph handle goes in as ONE node, between the nodes before it and after it, in
every replay, with no host step. Give the object that owns the graph, never its handle, and declare the arrays its captured
kernels use:

.. code-block:: python

   g.add(subgraph=cap.graph, reads={"y": y}, writes={"u": u}, name="damp")

``reads`` and ``writes`` are ``{name: array}`` of contiguous arrays; an array in both is read and written. They are the
declaration hawk orders the node by and checks a fork's branches by, and the captured kernels keep the arrays they were
captured with, so the same captured graph added again over other arrays is refused, and so is ``Graph.bind`` of an array the
node declares: capture again and build the graph again. ``name`` labels the node (default ``"graph"``), and a described graph
shows it as ``subgraph``. The node runs on the card its arrays are on; a graph that holds a memory allocation or a conditional
node is refused by the library when the graph is built, so capture without them.

**Its reverse.** For ``hawk.reverse`` a captured graph takes its own captured reverse, with the buffers that reverse was
captured over named on the same call, keyed by the names of ``reads`` and ``writes``:

.. code-block:: python

   g.add(subgraph=forward.graph, reads={"y": y}, writes={"u": u}, name="damp",
         vjp=backward.graph, value={"y": y_seen}, cotangent={"u": u_bar}, gradient={"y": y_bar})

At each reverse the library fills every ``value`` buffer with the array as the node read it, every ``cotangent`` buffer with
the gradient of the array it wrote (a float array of ``writes``), zeroes every ``gradient`` buffer, replays the reverse
graph, and adds each ``gradient`` buffer into the gradient of its array (a float array of ``reads``); an array in both has its
running gradient replaced, as a host step's does. A read array with no ``gradient`` buffer gets nothing. A ``value`` buffer may
be its own array only when the node only reads it and no later node writes it; any other reverse buffer is its own array, and
none of them is an array of the graph. ``grad=False`` holds the node constant (no ``vjp=``). With neither, a gradient that
flows through it is refused by the library, naming the node, and none is asked for when none flows. A reverse of a captured
graph is reported not bit-reproducible, so ``strict=True`` refuses it. A tangent (``hawk.diff.jvp``) through a captured graph
is refused: write it as a kernel.

**What you keep.** hawk cannot see into another library's kernels, so these are yours:

- the arrays the captured kernels use and you do not declare, which stay yours to keep alive;
- a reset or a new capture of the owner: hawk reads the handle again at every build and every ``launch`` and refuses a changed
  one, but a new graph at the same address is not seen;
- a wrong declaration: in a parallel branch it races;
- a partial write is declared in both ``reads`` and ``writes``, because a write-only declaration ends the gradient of the whole
  array;
- two graphs that share one reverse graph, reversed at once on two threads with two streams in scope, race on its buffers;
- a Warp reverse is captured with ``tape.zero()`` before ``tape.backward``, or the second replay adds into the stale
  gradients;
- the owner is not used on another thread while hawk builds, and the graph was captured on the card its arrays are on.

**Nothing is launched while a capture is open.** Every hawk call that queues device work (an eager launch, a copy or other
whole-array operation, a runner's run, a graph's ``launch``) is refused by name while a stream capture is open, because the
work would run outside the capture or end it. Capture your own work and add it with ``subgraph=`` instead, or add
``g.driver_graph()`` to your capture (see below). hawk asks the libraries you have already imported, never importing one: torch
(once its CUDA runtime is up), CuPy and Warp (once initialised), through each one's own query of its current stream, and the
stream in scope through the library. It does not see: a torch or CuPy capture on another thread; a capture on a non-blocking
stream that is neither the stream in scope nor a library's current stream; a library hawk does not ask (JAX, Numba,
cuda-python, a C++ extension, a raw driver call); a capture that opens between the check and the queuing. These are stated, not
refused.


Run some of the samples
^^^^^^^^^^^^^^^^^^^^^^^

A hawk kernel declared with ``samples=IndexSet()`` runs only the samples in a map you bind, as the arrays
``active_map`` and ``active_count``. Build them on the host with ``hawk.ActiveSet(positions=ids).arrays(plan)``
(or ``hawk.ActiveSet(mask=mask).arrays(plan)`` for a mask) and pass them to ``plan(...)`` or ``bind``:

.. code-block:: python

   planes = hawk.ActiveSet(positions=close_pairs).arrays(plan)   # the sample ids
   plan(pos=pos, d=d, **planes)

``plan(...)`` and ``bind`` check the map when they bind it (every id inside ``[0, extent)``, none twice) and name the
first bad position. A captured graph replays *without* that check. If you rewrite a bound map or its count in
place between replays, the contents are yours until you bind them again.

For a batch whose size changes from launch to launch, build the kernel with ``IndexSet(prefix=True)`` and bind with a
capacity. ``bind(..., capacity=n_max)`` makes the count array, and ``set_count(m)`` runs the first ``m`` samples of the
same bind and the same captured graph:

.. code-block:: python

   bound = plan.bind(x=x, y=y, capacity=8192)   # arrays hold 8192 samples
   bound.set_count(1000); bound.launch()        # 1000 samples
   bound.set_count(8192); bound.launch()        # all of them

Inside a builder block, pass the count array by name like any other array, ``kernel(x=x, y=y, active_count=count)``
(a one-cell ``uint32`` array; ``active_map`` the same way for ``IndexSet()``): the graph reads the count at each
launch. A count above the capacity is refused by name; bind again with a larger capacity. Writing the count array yourself,
without ``set_count``, is your contract: nothing then checks the count.

Large matrices and keyed sums
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

hawk splits a kernel into stages when a launch cannot do the job in one: a solve of a matrix past 32 by 32 (a team
of threads per matrix), a least-squares fit, a keyed block sum such as ``J^T J``, or an ordered ``hawk.scatter``.
hawk launches the stages in order inside the plan's graph, so they are captured and replayed like any other
node, and the answer is the same bits on every replay. ``plan(...)`` works on these kernels; a keyed output comes
back as ``(*payload, keys)``.

The stages need scratch (the matrices, a key log). hawk sizes it at bind and keeps it with the bound plan. A bind
whose scratch is larger than the free device memory is refused, naming the byte sum and the stage. Per-matrix
sizes are on aether's team linear algebra page.

An ordered scatter keeps a key log. hawk refills it on every launch, graph replays included, and checks the keys
afterwards: a key outside the target is reported by name. The error is raised at hawk's own next wait (a stream
synchronise, an hawk read-back, a device synchronise or the next launch), not at the scatter. A CuPy
``.get()`` is not one of those waits.

Fourier transforms
^^^^^^^^^^^^^^^^^^

``hawk.fft`` adds batched transforms as graph steps: ``hawk.fft.c2c``, ``r2c`` and ``c2r``. Complex data is a
float array whose last axis has extent 2, ``(re, im)``; hawk has no complex dtype.

.. code-block:: python

   import numpy as np
   import hawk

   @hawk.Graph.builder
   def spectrum(x) -> hawk.Graph:
       g = hawk.Graph()
       g.X = hawk.fft.c2c(x, axes=(1,))
       return g

   x = np.zeros((64, 1024, 2))                    # 64 signals of 1024 points: (re, im) pairs
   g = spectrum(x)
   g.launch()                                     # g.X holds the result

On the GPU pass cupy arrays the same way (``x = cupy.zeros((64, 1024, 2))``). Any array ``plan(...)`` takes works, and ``out=``
passes the caller's own buffer: a read-only one is refused.

The transform runs on the stream the graph is built on, allocates nothing when it runs, and is legal inside a
capture. Its plan is made when you build the node, so build the node first and capture after. The CPU runs
pocketfft and the GPU runs cuFFT; the GPU is served by the cuda backend, installed
with the ``cuda12`` or ``cuda13`` extra. The CPU and GPU results agree to rounding.

The derivative is the transform in the opposite direction, with the scaling pinned: the vjp of
``c2c(norm="backward")`` is the unscaled inverse. ``adjoint=True`` runs it as a step, and :func:`hawk.reverse` pulls an FFT node back through the same rule.

When a launch fails
^^^^^^^^^^^^^^^^^^^

hawk reads the launch status after every device launch (eager, graph instantiate and graph replay) and raises an
error naming the kernel. A bind whose per-thread local memory cannot fit the device is refused by name, before any
launch; hawk records the figure in the description (``launch.local_bytes``).

How the edges are found
-----------------------

For every pair of nodes hawk asks, on your own arrays, whether they share a
byte:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Edge
     - Meaning
   * - ``RAW``
     - *data flows*: read after write. The earlier node writes what the later
       one reads. This is the data flow, and the only kind a reverse pass
       follows.
   * - ``WAR``
     - *must wait to overwrite*: write after read. The later node overwrites
       what the earlier one read.
   * - ``WAW``
     - *same output*: write after write.

The test is stride-aware. Two column views of one ``(N, w)`` matrix do not
overlap, a view of the tail of an array overlaps the array. It is exact up to
a work cap and conservative past it: when in doubt hawk says *overlap*,
which can only add an edge or refuse a graph, never miss a conflict.
Scalars passed by value carry no edges.

``g.edges()`` returns them as ``Edge(src, dst, array, kind)``, indices into
``g.node_labels()``; ``edge.meaning`` gives the plain-words reading above. It
works before ``build()`` too.

What is refused
---------------

Each of these is a message that names what to change:

- **Siblings that race.** Two branches of one group where one writes what the
  other touches. The message names both nodes and both arrays, so you can give
  each branch its own array or put them in one branch.
- **Copy-bound arrays** (see above), at ``add``.
- **Derivative kernels.** A ``vjp``/``jvp`` kernel enters a graph only through
  ``hawk.diff``, never directly.
- **A node whose arrays are on both the host and the device,** or a
  ``backend=`` that disagrees with where the arrays live. A graph may hold
  host nodes and GPU nodes side by side; a transfer is a node of its own,
  ``hawk.copy`` (see :doc:`/content/graphs/graph_across_devices`).
- **An empty graph, a second build, adding to a built graph.**
- **A conditional that is already another graph's.**

Build, launch, and what you get
-------------------------------

``build(backend=None)`` infers the backend from the arrays (``backend="cpu"``
or ``"gpu"`` states it). On the GPU it captures once (the ``captures`` counter
moves by one, so does ``graph_builds``); ``launch(n)`` then replays.
``enqueue(n)`` replays without waiting and ``synchronize()`` waits, exactly as on
:class:`~hawk.GraphPipeline`; on the CPU ``enqueue`` is ``launch``.
``g.backend`` is ``"gpu"``, ``"cpu"`` or ``None`` before the build, and
``g.schedule`` says how each stage runs (``"capture"`` on the GPU,
``"work_share"`` or ``"branch_tasks"`` on the CPU, see below).

CPU schedules
-------------

On the CPU a stage runs one of two ways, and ``build`` picks per stage:

- ``"work_share"``: the stage's nodes run one after another, each spread over
  the whole thread team. This is the right shape when a node has enough
  samples to keep every core busy, and it is the schedule of every plain
  (non-fork) stage.
- ``"branch_tasks"``: the independent branches of a fork/join stage run at the
  same time, each branch's nodes in order on one thread, in a single native
  call that releases the GIL. This is the right shape for small batches (the
  control and MPC regime), where a team barrier per node costs more than the
  node: on a typical 8-core machine eight 16-node branches over 1024 samples
  run several times faster this way.

The choice is a fixed rule, not a heuristic: ``branch_tasks`` when the stage
is a fork/join with at least two branches, the host team has at least two
threads, there are at most 4096 samples
and every node is a plan launch;
otherwise ``work_share``. A branch holding a conditional or an
:func:`~hawk.host_step` Python callable always work-shares, because Python
code cannot run inside the native branch runner. The rule is evaluated at ``build`` with
the team size of that moment, and ``g.schedule`` reports the result.

Both schedules give bit-identical results to a serial run, and so does any
thread count: a node is a per-sample kernel, so how its samples are cut across
threads changes nothing, and a branch's nodes always run in order. A stage is
one launch of hawk's host thread pool (see :doc:`/content/howto_threading`), and launches
never nest: a launch from inside another launch runs on the calling thread.

Using one graph from several threads
------------------------------------

Distinct graphs run at the same time without any care. One graph shared by
several threads is safe too: a second thread that calls ``build``, ``launch``
or ``enqueue`` while one is in flight waits for it and then runs, and is never
handed a half-built state. Looking at a graph (below) takes no guard and never gets in the way.

Choosing fused or split kernels: ``dispatch=``
----------------------------------------------

A hawk kernel can declare a dispatch group with ``strategy="auto"``: a
``switch`` over a per-sample selector. ``dispatch=`` on :meth:`hawk.Graph.build`
and :func:`hawk.simulate` says how those groups run. ``None`` (the default)
keeps every group the author declared and decides the ``"auto"`` ones by
measurement: the model starts fused, counts how many samples take each branch
and, every 16 steps, splits the group into one kernel per branch when that is
predicted to be at least 15 % faster (and fuses it again when the gain falls
under 5 %). A strategy name (``"switch"``, ``"segmented"``, ``"predicated"``) or
a ``{group: strategy}`` dict forces the ``"auto"`` groups; a group the author
gave a strategy is never overridden. A built graph is one fixed structure, so
``Graph.build`` takes ``"switch"`` and ``"predicated"`` only; the split is
decided as a run goes, in :func:`hawk.simulate`. What was chosen is in
``graph.dispatch`` and ``result.report.dispatch``.

Seeing your graph
-----------------

Print it:

.. code-block:: python

   g.show()          # or print(g), or str(g)

.. code-block:: text

   hawk.Graph  4 nodes · 1 group · backend: cpu

     stage 0 work_share          ┌─────────┐
                                 │ <seed>  │
                                 └────┬────┘
                                      x
                             ┌────────┴────┐
     stage 1 work_share ┌────┴────┐   ┌────┴────┐
                        │ <left>  │   │ <right> │
                        └────┬────┘   └────┬────┘
                             left_out      right_out
                             └────────┬────┘
                             ┌─ skip if guard ─┐
     stage 2 work_share      │ ┌──────┴──────┐ │
                             │ │  <combine>  │ │
                             │ └─────────────┘ │
                             └─────────────────┘

Each node is a box on its stage, the array names sit under the node that
writes them, a conditional is a frame carrying its label (``skip if guard``,
``repeat ≤ N``), a host-step node's name is wrapped in ``<>``, and after ``build()``
each stage shows how it runs. The header line says what the graph is so far
(and ``recorded`` once the graph records for a reverse pass). It works on the
graph as it stands, built or not.

Draw it, with matplotlib (installed separately: ``pip install matplotlib``):

.. code-block:: python

   fig = g.plot()                    # a matplotlib Figure
   fig.savefig("graph.png")

.. figure:: _figures/graph_fork_join.png
   :alt: A seed node feeding two parallel nodes, left and right, which join in a combine node inside a "skip if guard" frame.
   :width: 70%
   :align: center

   ``g.plot()`` on the graph above. Dashed boxes are host-step nodes, the dashed
   frame is the conditional, the labels on the arrows are the arrays.

``plot(ax=None, edge_labels=True, show_schedule=True)`` draws into your own
axes if you pass one. The figure it makes is a plain ``matplotlib.figure.Figure``
(no pyplot state), so it is safe on a machine with no display.

For your own docs and tools there are two text formats:

.. code-block:: python

   print(g.to_mermaid())     # flowchart TD ... paste into a Markdown page
   print(g.to_dot())         # Graphviz DOT

All four pictures come from one layout engine (C++, shared with the C++ graphs
described in :doc:`/content/graphs/graph_view`), so they always agree.

Handing a graph to another runtime
----------------------------------

A built graph can run inside another runtime's own CUDA graph or OpenMP region.

On the GPU
^^^^^^^^^^

A runtime that builds its own CUDA graph (a C++ propagator, say) can run a built hawk graph as one child node of
it; this is the way round when a capture is open, since hawk launches nothing inside one (see "A graph in the graph" above for the other
direction). ``g.driver_graph()`` returns a ``DriverGraph``; its ``.handle`` is the integer value of the graph's ``cudaGraph_t``:

.. code-block:: python

   h = g.driver_graph()
   # in the other runtime, now: cudaGraphAddChildGraphNode(&node, parent, deps, n, (cudaGraph_t)h.handle)

Things to know:

- **The handle is borrowed.** It is the library's own graph, not a clone: never destroy it. It is valid while the
  ``DriverGraph`` (which holds the hawk graph, and so its bound arrays) is alive, so keep it for as long as the parent graph can run.
- **Add it now.** ``cudaGraphAddChildGraphNode`` copies the graph; its host nodes still refer to the hawk graph.
- **What is refused**, with a ``HawkError`` that names the reason: a graph of a CPU; a graph that is more than one capture
  (a runner's run, a host step), and a graph not yet built.
- **Streams do not cross.** Nothing captured on hawk's stream stays a dependency of the child: order it yourself
  in the parent graph.

On the CPU
^^^^^^^^^^

``g.host_table()`` freezes a built graph into a table of its stages. Its
``.handle`` is the address of a ``const eagle_host_table*`` (``eagle/plugin/graph_handoff.h``,
plain C); a runtime that already has an OpenMP region runs the graph inside it::

    #pragma omp parallel
    {
        int status = eagle_host_table_run(table);   /* 0 on success */
    }

The traps, each refused or documented rather than silent:

- Every thread of the region must call ``eagle_host_table_run``. The nodes share their tiles
  across the caller's threads with a barrier after each node, so a call from only some of the
  threads deadlocks. Called outside any region it opens its own.
- The table is a snapshot of the arrays bound when it was made. ``bind`` or a rebuild makes it
  stale; ``eagle_host_table_run`` then returns a nonzero status
  (``eagle_host_table_message`` has the words) and runs nothing. Ask the graph for a new table.
- Keep the handle object, or the graph, alive while the table runs; the table holds the graph
  and so its arrays.
- A graph with a node of your own code (:func:`~hawk.host_step`), or a plan that keeps run
  state, has no table: ``host_table()`` raises and names the node.
- The entry never takes the GIL. Per-sample nodes give the same bits as ``launch``.

Where next
----------

- :doc:`/content/graphs/graph_forms`: every form of the builder, executed; :doc:`/content/under_the_hood`: how it works.
- :doc:`/content/graphs/tutorial_graph_model`: build, inspect and break a graph, hands on.
- :doc:`/content/graphs/graph_view`: print and lay out a C++ graph with the same engine.
- :doc:`/content/graphs/cuda_graphs`: the C++ capture/replay machinery a GPU build lowers to.
