Run until done
==============


A step kernel can finish its own samples: it assigns its ``terminated`` mask
(``terminated = t >= t_final``). :func:`hawk.until_done` runs the whole batch
until every sample is done:

.. code-block:: python

   report = hawk.until_done(kernel, max_steps=10_000,
                            x=x, v=v, k=k, omega=omega, dt=1e-3).run()
   assert report.done            # report.launches, .compactions, .reorders, ...

The first argument is a plan, a kernel, a bound :func:`hawk.host_step` or a
built :class:`hawk.Graph` (or an iterable of them, run as one step in the
order written). The call binds the arrays once: the caller passes every array
but the finished counter, which the runner owns, and, optionally, the
``terminated`` mask (an omitted mask starts all-false, an omitted output is
made, zeroed). It builds a loop guarded by the count of finished samples and,
for a kernel built with :class:`hawk.ext.Guard` ``(active_set=True)``, the compaction cadence of
the :class:`hawk.ActiveSet` given as ``active=`` (``every=`` steps,
``reorder=theta`` for the physical reorder). Whether it compacts is read off
the kernel, never a flag. On a device the loop is captured once on the first
run and replayed after; a reordering run ends with the arrays back in the
order they were bound.

:func:`hawk.until_done` returns a :class:`hawk.runner.Runner`:
``runner.run()`` runs (a second run continues from the current mask, so it
launches nothing once everything is done), ``runner.reset()`` clears the mask
and the counter, and ``runner.pipeline`` is the :class:`hawk.Graph` to
compose into a larger :class:`hawk.GraphPipeline`.
:meth:`hawk.runner.Runner.figures` is the one read-back of what the library
chose: the loop's ``mode`` and the resolved ``block``, ``chunk`` and ``grid``
(``-1`` where the loop has none).

Letting the run pick the steps per launch
-----------------------------------------

A kernel built with ``@hawk.kernel(steps="auto")`` (or
``hawk.steps(kernel, "auto")``) takes a variable number of steps per launch;
the library picks it after each launch from the rate at which samples finish.
The same call runs it; nothing else changes for the caller:

.. code-block:: python

   report = hawk.until_done(kernel, max_steps=10_000, x=x, v=v, dt=1e-3).run()
   report.launches_by_k          # {lower bound: count} over power-of-two bins
   assert report.steps <= 10_000 # the steps the loop ran, never above max_steps

The last launch takes exactly the steps left, so no sample takes more than
``max_steps`` steps. :attr:`hawk.runner.RunReport.steps` is the steps the loop
ran: a sample still running at the end took exactly that many, and the
longest-running sample of a finished batch may have stopped inside the last
launch (``report.exact_steps`` is ``True`` when ``steps`` is exactly what that
sample attempted). The cadence is the library's, so ``every=`` is refused for
such a kernel; ``reorder=theta`` still opts into the physical reorder.

Termination is discrete: a ``vjp``/``jvp`` derived from a finishing kernel
does not finish samples (it zeroes terminated samples). Launch the derived
kernels before the primal in a step, so they read the mask as it was when the
step began.

What a run reports
------------------

:class:`hawk.runner.RunReport` carries ``n``, ``finished``, ``launches``,
``steps``, ``compactions``, ``reorders``, ``mapped``, ``done``, ``wall_s`` and
``build_s``. ``slot_fill`` is the share of launch slots that held a live
sample; it is set only for a runner made with ``slot_fill=True`` whose run
launched the persistent entry, ``None`` otherwise. Pair the loop's figures with
:meth:`hawk.runtime.BoundPlan.entry_reports`, whose entries carry registers,
local memory, ``text_bytes`` (code size) and ``demand`` (threads per SM the
launch asks for).
