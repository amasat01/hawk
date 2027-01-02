Scan and compaction
===================

``hawk.scan`` — prefix scan
---------------------------

:func:`hawk.scan` computes an inclusive or exclusive prefix fold (``"sum"``,
``"min"`` or ``"max"``) of a one-axis array, in parallel. It is the foundation
for array compaction: scanning a 0/1 selection mask yields the scatter offsets
of the selected elements.

.. code-block:: python

   import numpy as np
   import hawk

   flags = np.array([1, 0, 1, 1, 0, 1], dtype=np.int32)
   offsets = hawk.scan(flags, "sum", exclusive=True)    # [0 1 1 2 3 3]

An integer sum is exact; a real sum has the same bits on every run but is not
the bits of a left-to-right loop.

``hawk.compact`` — the kept samples
-----------------------------------

:func:`hawk.compact` takes a bool array and returns ``(kept, count)``:
``kept[:count]`` holds the indices of the set samples in ascending order and
``count`` is a one-element ``uint32`` array with their number. Nothing is
moved: a per-sample kernel that reads the index map (thread ``t`` takes sample
``kept[t]``, exiting at ``count``) packs the live samples into full warps while
every sample's data stays in its own slot.

.. code-block:: python

   keep = np.arange(100) % 3 == 0
   kept, count = hawk.compact(keep)
   int(count[0]), kept[:count[0]][:4]                   # 34, [0 3 6 9]

Inside a graph built by hand, :func:`hawk.compact` is recorded as a plain node
and ``count`` can be the condition of an ``if`` or a loop limit.

Compaction in a run
-------------------

A runner compacts every few steps when it is given
``active=hawk.ActiveSet(every=)``; see :doc:`run_until_done`. For a plain
launch, :class:`hawk.ActiveSet` states the set: ``hawk.ActiveSet(mask=done)``
(set = finished) or ``hawk.ActiveSet(positions=...)`` (the entries of the map,
in the order the launch runs them), and ``active.arrays(plan)`` returns the map
and count arrays to bind with ``plan.bind(**active.arrays(plan))``. A kernel
emitted for groups of samples reads group indices: a mask is compacted by group,
so a group with one live sample runs in full, and ``positions`` are group
indices. A set that compacts at another group than the kernel declares is
refused at bind, naming both groups.
