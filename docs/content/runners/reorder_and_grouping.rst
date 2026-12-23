Reorder
=======

The occasional physical reorder
-------------------------------

A compaction keeps the live samples' warps full, but as the batch thins out its
gathers touch memory further and further apart. The reorder restores
contiguity without changing any address: it permutes every per-sample array
the runner binds **in place**, so the kept samples fill the front of each array
in ascending sample order and the finished ones follow them. Pointers baked
into a captured loop stay valid.

When to reorder is decided by the library at each compaction. It looks at how
many aligned groups of 32 samples hold at least one live sample, and reorders
when the live samples fill less than ``theta`` of the warps they occupy, a
reorder would shrink the span, and the span is large enough for the moves to
pay (4096 samples). A clumped finishing order (the live samples already
contiguous) never fires; a random one fires about once per halving of the live
set.

From Python the reorder is an explicit opt-in on the runner:

.. code-block:: python

   runner = hawk.until_done(kernel, max_steps=10_000,
                            active=hawk.ActiveSet(every=16, reorder=0.5), **planes)

``reorder=theta`` is the threshold above; ``ActiveSet(every=N)`` alone
compacts and never reorders. After the run every array is back in the order it
was bound, so the caller sees sample ``i`` at position ``i``.
:attr:`hawk.runner.RunReport.reorders` counts the reorders the run made.

**When it pays.** On the performance card's oscillator (a memory-bound RK4
step, stop steps spread over two decades, Quadro P2000) it pays on the
spread-1000 distribution from about 1e5 samples: the saving grows with the
batch size, while a uniform batch (nothing to reorder) costs a little more, and
a spread-100 batch (few samples left to recover) can lose. Below that it does
not pay: the extra conditional node per loop iteration and the map-routed stop
rule cost more than the coalescing recovers. Use compaction alone for small
batches, and for compute-bound steps, where the map is already close to the
dense ideal. The reorder pays on memory-bound kernels, where gathers through a
thin map dominate.

**Arrays in pinned host memory.** An array may live in mapped pinned host memory
(for example ``cupyx.empty_pinned``): the device reads and writes it over the
bus, and the result is byte-identical to the device-memory path. The host must
not touch an array between a launch and the stream's synchronisation. Pageable
memory is not addressable by the device and is refused by the library.
