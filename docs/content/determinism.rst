Same bits, every time
=====================

.. contents:: On this page
   :local:
   :depth: 2

Adding up a million floating-point numbers sounds like it has one right
answer. It does not: floating-point addition is not associative, so
``(a + b) + c`` and ``a + (b + c)`` can differ in the last bits, and a parallel
sum is free to group the additions however its threads happen to split the
work. The usual symptom is a total that changes when you change the number of
OpenMP threads, or move from one machine to another, even though nothing about
your data changed.

hawk's answer is to fix the grouping. Its sum is defined as one specific
tree of additions — the **canonical tree** — and every implementation computes
exactly that tree. This page explains the tree, what it promises, and what it
deliberately does not.

The canonical tree
------------------

Cut the samples, in sample order, into **leaf blocks** of 256 consecutive
samples (the last block may be shorter).

1. **Leaf.** Inside a block, slot ``t`` is combined with slot ``t + 128``, then
   ``t + 64``, and so on down to ``t + 1``. This is the shape a 256-thread CUDA
   block naturally uses in shared memory; the host runs the same steps in the
   same order. A slot past the end of the data is simply absent (it is not
   padded with zeros, which would flip a ``-0.0`` result to ``+0.0``).
2. **Pairwise levels.** The leaf results, in block order, are combined in
   pairs: ``(0, 1)``, ``(2, 3)``, ... If a level has an odd number of nodes,
   the last one is carried up unchanged. Repeat until one value is left.

That value is the answer. Because it is a function of the values in sample
order and nothing else, it does not depend on how many OpenMP threads ran, on
how the host scheduled the leaves, or on the CUDA grid.

.. code-block:: cpp

   #include <eagle/eagle.h>

   // Host: identical bits for OMP_NUM_THREADS = 1, 2, 4, 8, ...
   double total = hawk::cpu::Reduction<double, aether::SumOp<double>>::reduce(
       hostRef, /* init= */ 0.0);

   // Or call the tree directly, on any callable in(i):
   double same = hawk::reduce::canonical::reduce<double, aether::SumOp<double>>(
       hostRef, hostRef.samples());

``cpu::Reduction`` uses the tree for floating-point sums and for any operator
you supply yourself. Integer sums, ``MaxOp`` and ``LogicalAndOp`` are exactly
associative, so they keep their native OpenMP clauses: any schedule gives the
same value.

On the GPU
----------

``hawk::reduce::canonical::enqueue`` computes the same tree on a stream: one
256-thread block per leaf, then one small kernel per pairwise level. For a sum
whose operands and additions are the same, the device result matches the host
result bit for bit.

.. code-block:: cpp

   const idx_t nl = hawk::reduce::canonical::deviceWorkElems(n);
   auto a = hawk::makeArray<double>(nl);
   auto b = hawk::makeArray<double>(nl);
   a.upload(); b.upload();

   double* result = hawk::reduce::canonical::enqueue<double, aether::SumOp<double>>(
       arr.deviceView().as_const(), n, a.deviceView().data(),
       b.deviceView().data(), stream);
   // after the stream has run, element 0 behind `result` holds the sum

Splitting the work into chunks
------------------------------

When the data arrives in pieces you can reduce each piece and combine the
results, and still get the same bits as one big reduction. The rule is that
every chunk holds ``256 * 2^q`` samples (the last may be shorter) and the chunk
results are combined with the **same pairwise function** — each chunk is then
exactly one subtree of the big tree. ``reduceChunked`` does this and refuses a
chunk size that breaks the rule.

Two things look equivalent and are not: folding the chunk results from left to
right, and choosing a chunk of, say, three leaves. Both change the grouping and
therefore the bits. hawk's own tests plant exactly these wrong orders and
require that they *do* differ from the canonical result, so the checks cannot
pass by accident.

In a graph: ``hawk.reduce``
----------------------------

From Python the canonical tree is a node of :class:`hawk.Graph`.
``hawk.reduce(x, "sum")`` reads the array ``x`` and gives one value per column
(a ``(n,)`` array is one column; ``out=`` passes your own result array); ``op`` is
``"sum"``, ``"max"``, ``"min"``, ``"all"`` or ``"any"`` (numpy's names). Inside a
graph builder it is recorded as a node. Because the node declares what it reads and writes, hawk derives its
place in the graph for you: after the nodes that produce ``x``, before the
nodes that read ``out``, including after a fork/join.

.. code-block:: python

   import hawk

   @hawk.Graph.builder
   def build(energy) -> hawk.Graph:
       g = hawk.Graph()
       g.total = hawk.reduce(energy, "sum")
       return g

   g = build(energy)
   g.launch()          # the same bits with 1 thread or 64

On numpy arrays the node runs the host tree; on cupy arrays it enqueues the
device tree on the stream being captured, with two small work buffers owned by
the built graph. Launch it as many times as you like: each launch gives the
same bits for the same values, and a numpy ``x`` and its cupy copy give the
same bits too. A floating-point ``"sum"`` is where the order matters. For
integers, ``"max"`` and ``"all"`` every order gives the same value, and the
node simply uses the same tree.

Contracts
~~~~~~~~~

A floating-point sum takes ``contract=``. Both contracts run the same leaf blocks; they
differ in how the leaf results are combined.

* ``"compensated"`` (the default) is an accurate sum. On the GPU it commits the leaves with
  two-sum atomics, so the bits can differ from run to run; the CPU gives the fixed order.
* ``"fixed"`` combines the leaves pairwise, level by level: the same bits on every run,
  every thread count, CPU and GPU.

Integer sums, ``"max"``, ``"min"``, ``"all"`` and ``"any"`` are exact and ignore the contract.
An earlier release's ``policy=`` is refused by name, with this mapping.

A float64 sum on a GPU with slow FP64 takes a different path. Each term is added exactly
into a wide integer, using integer instructions only, and the leaves are combined in the
fixed pairwise levels under both contracts. The result is the same bits on every run, and
the host runs the same integer arithmetic, so host and device agree too; it is also about
2.5 times faster on those GPUs. float32 sums, and float64 on GPUs with fast FP64, use the
compensated sums above.

.. code-block:: python

   total = hawk.reduce(energy, "sum", contract="fixed")

.. _determinism-cells:

Cells from a kernel
-------------------

A hawk kernel that stores ``hawk.sum(x)`` (or ``hawk.mean(x)``, ``hawk.max(x)``,
``hawk.min(x)``) to a ``Mutable`` output makes a **cell**: one value for the whole batch. The
kernel does not write that value itself. It writes **rows**, one partial per 32 samples.
A vector or matrix cell is one such row per entry.

hawk turns rows into the cell with ``hawk.reduce``, taking the rows as ``x`` and, for
``"max"``/``"min"``, the operation as ``op``; there is no companion array of corrections. Every
runtime call that launches such a kernel does this for you: ``hawk.deploy(...)(...)`` and
``hawk.simulate`` return the cell finished, as a one-element array (a vector cell is one
element per column). The scratch for the rows is made once per kernel and sample count, never
per launch, so it is safe inside a captured graph. Calling the compiled kernel with
``hawk.run`` gives the same cell, added on the host, bitwise equal to ``contract="fixed"``.

Inside ``jax.jit`` the JAX bridge finishes the cells in the same XLA call; see
:doc:`/content/bridges/use_hawk_with_jax`. Where the bits must be fixed, take the cell from ``hawk.run``.

Reading a total later in the same kernel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A kernel that reads a reduced value after computing it, such as
``z = x / hawk.sum(x)``, is built as stages: one launch, the finish of its
cells, then the next launch, with the description listing them under ``stages``.
``plan(...)`` and ``Plan.bind`` run the stages in sequence, and so does every runtime call built on
them: a ``Graph``, the reverse, and the torch, JAX and Warp bridges. ``hawk.until_done``
and ``hawk.simulate`` launch one kernel per step and cannot run the finish between stages,
so they refuse a split kernel by name (``'<kernel>' runs in N stages; <runtime call> runs single-stage kernels in this release``); use ``hawk.deploy(kernel)(...)`` or ``.bind``.

Limits
~~~~~~

* A kernel's cells fold across the samples of one device; folding across several processes is not offered.

.. _determinism-contract:

What each contract promises
---------------------------

One table for every sum hawk finish: ``hawk.reduce``, a hawk ``hawk.sum`` stored to a cell, a keyed
``hawk.sum(x, over=...)`` and a ``hawk.scatter``. ``contract=`` picks the row (a ``hawk.reduce`` takes ``"compensated"`` or ``"fixed"``; a ``hawk.scatter``, ``"auto"``, ``"compensated"``, ``"ordered"`` or ``"plain"``).

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - ``contract=``
     - Same bits on every run?
     - Error of the sum
   * - ``"fixed"`` (reduce), ``"ordered"`` (scatter)
     - **Yes**: every run, every thread count, CPU and GPU. No atomics anywhere. A scatter adds each key's lanes
       in fixed chunks of sample order, so the same sample count and target size give the same bits; a different
       sample count or target size can differ from ``np.add.at`` in the last bits.
     - Plain floating-point addition in that fixed order. It grows with the number of terms.
   * - ``"compensated"``
     - CPU: yes (it runs the fixed order). GPU: no, the leaves commit with two-sum atomics, so the last bits can
       change from run to run. A scatter keeps its correction in a companion array hawk owns.
     - The tightest: a correction term is kept.
   * - ``"auto"`` (default)
     - As ``"compensated"`` in this release for ``hawk.reduce``. For a hawk sum over samples, the fast form
       (atomics or a segmented sum).
     - Bound grows with the number of terms for the fast form.
   * - ``"plain"`` (scatter only)
     - No: the atomic add alone.
     - Bound grows with the number of terms.

Things that are not a contract:

* ``"max"``, ``"min"``, ``"all"`` and integer sums are exact. Any order gives the same value.
* A keyed sum under an index set (``samples=IndexSet()``) adds in the order the samples arrive. It matches a dense
  launch to the ULP contract, not bit for bit. Use ``"ordered"`` when the bits must not move.
* A bound index-set map or count rewritten in place is the caller's own responsibility until it is bound again.
* ``hawk.fft`` runs pocketfft on the CPU (bit-identical for any thread count) and cuFFT on the GPU. The two
  agree to rounding, not bit for bit.
* A ``float32`` sum is not the same number as the ``float64`` one under any contract; compare within a tolerance.

What is promised, and what is not
---------------------------------

* The canonical tree is **fixed-order and atomic-free**: run-to-run identical,
  and on the CPU identical for every thread count.
* ``hawk::cuda::Reduction`` (the block-iterated GPU reducer) keeps serving C++
  users under a weaker promise: fixed order *for a given launch geometry*. It
  is not the canonical tree.
* A scatter-add that accumulates from many threads with atomics is outside this
  promise: the order in which atomics land is not fixed.

.. seealso::

   ``module_reduce`` — the reduction module, and
   ``api_reduce`` — the API reference.
