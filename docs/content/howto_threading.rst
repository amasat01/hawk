Threading
=========

Threads may share one plan, graph or runner. The library's context admits one
calling thread at a time: a second thread that calls while another is inside
waits for it and then runs, so each call returns its own correct result. It is
never refused and never handed a half-built state. Separate objects run in
parallel without any care.

.. code-block:: python

   import threading, hawk

   # one runner per thread, or one runner shared by two threads: both are correct
   def work(plan, planes):
       runner = hawk.until_done(plan, max_steps=10_000, **planes)
       runner.run()

A graph's runs stay ordered across threads: the first stage of each run waits
on the device for the run before it, whichever thread launched it.

Inside the package, module-level state is limited to read-only tables, locked
tallies and idempotent memos (computing the same value twice is harmless); a
test enforces it, so importing hawk from many threads is safe.

Host threads
------------

Host stages run on hawk's own thread pool, created at the first launch that
needs more than one thread. Its threads wait for work by spinning briefly and
then sleeping, so on a busy machine an idle hawk thread gives its core back.

The budget is one number for the whole process: ``hawk.set_host_threads(N)``
sets it (``None`` restores the library's default) and ``hawk.host_threads()``
reads what the library states. A launch from inside another host launch, or
while another thread's launch holds the pool, runs on its own thread, so
launches never nest and never wait for each other. Inside your own OpenMP
parallel region, launch from one thread (or hand the graph over as a host
table, see :doc:`/content/graphs/graph_model`); every thread that launches
there would otherwise compete for the pool.

``os.fork`` is supported: the child builds its own pool at its first launch, and
hawk's launches make no OpenMP call. Forking while another thread makes its
first call into an OpenMP runtime (an OpenMP-backed op, or your own parallel
region) can hang the child under libomp: that is a limit of the runtime, not of hawk.

Free-threaded CPython (3.14t and 3.15t) is supported and tested in CI. See
:doc:`/content/graphs/graph_model` for the graph guard in context and :doc:`/content/installation` for
the free-threaded install notes.
