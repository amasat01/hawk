Interoperability contract
=========================

.. note::

   New here? :doc:`/content/interop` walks through numpy, cupy, torch, NVIDIA
   Warp and JAX crossing the same launcher, worked in a notebook, before this page's
   contract and refusal rules. hawk's `arrays and roles
   <https://amasat01.github.io/hawk/content/vocabulary.html>`__ vocabulary
   (``Mutable``, ``Scalar``, ``Vector``) is what the shapes below are shapes
   *of*.

Any array that speaks DLPack (NumPy, CuPy, PyTorch, NVIDIA Warp or JAX) is
taken by hawk with no copy, with correct stream ordering and lifetime.
:func:`hawk.import_buffer` is the explicit way in: it checks an array against what
the consumer needs and returns it.

.. code-block:: python

   import numpy as np
   import hawk

   a = np.zeros(1024)
   b = hawk.import_buffer(a, hawk.Requirements(dtype="float64", contiguous=True))
   np.shares_memory(a, b)                   # True: zero-copy

On the host the result is a NumPy array sharing the memory of ``obj``; for memory
in a device it is ``obj`` itself. An object that exports no DLPack is refused.

Requirements and refusals
-------------------------

:class:`hawk.Requirements` states what a consumer needs of a buffer: ``dtype``,
``count`` (cells) or ``shape``, ``contiguous``, ``alignment`` (the byte
multiple of the first cell's address), ``device`` and ``writable``. A field left
at its default is not checked. A read-only kernel input accepts any buffer; a
writable one (``Mutable``) needs ``writable=True``, which a read-only array
does not meet.

A failure raises :class:`hawk.errors.BufferRequirementError` (a :class:`hawk.HawkError`) naming
every check that failed, one clause each:

.. code-block:: text

   hawk.import_buffer: dtype: required float64, got DLPack type 2 of 32 bits; count: required 10, got 5
   hawk.import_buffer: writable: required writable memory, got read-only

Your stream, and results in your library
----------------------------------------

**hawk's stream.** With nothing open, hawk works on the default stream. It never
reads CuPy's or torch's current stream, so opening one of theirs changes nothing
for hawk. To put hawk's work on your stream, write ``with hawk.Stream(s):``,
where ``s`` is a raw handle or an object with ``__cuda_stream__``; hawk turns it
into a raw handle once, at that boundary. Scopes nest per thread. Reading a
result (:func:`hawk.to_numpy`, or an import by another array library) waits for
hawk's own streams and, inside the scope, for the adopted one. After the scope
has ended, work queued on your stream is yours to wait for before reading.

A raw int handle is your contract: hawk does not check that it is a live stream,
or that it belongs to the right device. Pass a stream object when you have one.

**Results.** :class:`hawk.plans.Plan` called with arrays returns arrays in the memory the
inputs were in: NumPy arrays for host inputs, and for a device array an object
that exports DLPack, which your array library reads with its ``from_dlpack``.
:func:`hawk.to_numpy` converts a whole result to NumPy, and
``hawk.asarray(x, device="cuda:0")`` puts an array in the memory of a device. A
complex array is refused by name: hold the ``(re, im)`` pairs as a float array
with a trailing axis of 2.

Certification
-------------

NVIDIA Warp is certified through this same layer: any ``__dlpack__`` + ``__dlpack_device__`` producer already reaches
:func:`hawk.import_buffer`. A ``wp.array`` imports zero-copy
(``WP-IN-CUDA-ALIAS``) — Warp speaks legacy (pre-1.0) DLPack in the version the
tests pin, so its access flag reports ``"unknown"`` — and exports back zero-copy via
``wp.from_dlpack`` (``WP-OUT-CUDA-ALIAS``); the stream contract above is
honoured end to end, producer side (``STREAM-WARP-PRODUCER-ORDER``). ``hawk.frameworks.BRIDGES`` states
which bridges are certified, with the test files that are their evidence.

``hawk.frameworks.warp`` runs a hawk kernel on Warp arrays directly, with ``wp.Tape`` gradients; the Warp page walks through
it. A Warp capture is a graph you add to a hawk graph with ``g.add(subgraph=...)``, never a place a hawk call is made.

JAX is certified the same way. JAX publishes wheels for Python 3.12 and
newer, and no 3.13 free-threaded build; its CUDA 12 build supports Pascal
and newer, and its CUDA 13 build supports newer GPUs only. JAX arrays are
immutable, so the rules differ from the writable frameworks:

* A JAX array in a read-only role (state vectors, per-sample arrays, tables,
  uniforms) is imported without a copy on CUDA (``JX-IN-CUDA-ALIAS``) and
  uploaded on the CPU (``JX-IN-CPU-COPY``). JAX speaks legacy DLPack, so its
  access flag reports ``"unknown"``.
* A JAX array in a role the kernel writes (``out=``, ``terminated``, a
  ``Mutable`` array, a written host buffer) is refused by name and left
  unchanged (``JX-IN-WRITE-REFUSED``), because a copy would drop the kernel's
  update.
* The JAX result on CUDA is hawk's own result buffer; hawk never writes it
  again (``JX-OUT-CUDA-ALIAS``). Zero-copy in, zero-copy out, never written in
  place.
* hawk imports a JAX array with its current stream passed to ``__dlpack__``,
  so a JAX operation still running on the GPU is waited for on the device
  (``STREAM-JAX-PRODUCER-ORDER``). The result is synchronized before it is
  handed back to JAX.

The bridge ``hawk.frameworks.jax.function``, which runs a hawk kernel as an
XLA custom call on XLA's own buffers and stream, is certified by four more rows:

* On the CPU platform the kernel reads XLA's host buffers in place and the
  result is a fresh XLA-owned buffer (``JX-FFI-CPU-ALIAS``).
* Outputs are XLA-allocated and zero where the kernel writes nothing, on CPU and
  CUDA, even when the allocator held old data; a donated mask comes back at the
  same address and one that was not donated is left intact
  (``JX-OUT-XLA-OWNED``).
* Eager, ``jit``, a ``vmap``-folded batch and a ``lax.scan`` of steps agree: bit
  for bit on CUDA and on the exact host profiles, within a few ULP on
  ``native-vector-math`` (``JX-JIT-INVARIANCE``).
* In one ``jit``, a kernel after a long-running XLA operation runs on XLA's
  stream: the call returns without a host wait and reads the finished values
  (``STREAM-JAX-FFI-ORDER``).
* ``grad``, ``jit(grad)``, ``vmap(grad)``, ``jacfwd`` and ``jacrev`` of a kernel
  match the same law written in plain JAX, on CPU and CUDA
  (``JX-GRAD-TRANSFORMS``).

Three more rows cover JAX code inside an hawk graph:

* A JAX step between hawk stages runs in order on the device, its result stays
  alive until hawk's copy of it is done, and the host does not wait
  (``STREAM-JAX-INJECT-ORDER``).
* A JAX call in a host-synchronized node is seen by the next stage
  (``JX-INJECT-HOST``).
* A carried-state kernel in ``jit(while_loop)`` gives the run-until-done answer,
  and ``grad`` of a ``scan`` over it matches a plain JAX reference
  (``JX-LOOP-INVARIANCE``).


Layouts
-------

A per-sample vector array is **component-major**: a ``Vector[3]`` array over
``N`` samples is shaped ``(3, N)``, one contiguous row per component, so a
per-component access is coalesced. Most NumPy, PyTorch and JAX code stores
per-sample vectors **sample-major**, ``(N, 3)``. hawk's runtime binds by
address and never copies, so it accepts:

- An array whose shape is the declared component-major one, as given.
- A sample-major array whose transpose is C-contiguous (for example ``x.T`` of a
  contiguous ``(3, N)`` array): it already holds the component-major bytes and is
  bound as that view.
- A sample-major array marked with ``hawk.samples_first(x)`` (or
  ``hawk.samples_last(x)`` for ``(3, N)``), when it is such a view. The marker is
  honoured for any shape, and one that contradicts the shape is refused naming
  the argument.

Any other sample-major array is refused, naming the argument, its shape and the
fixes: pass ``np.ascontiguousarray(x.T)``, allocate it as ``(3, N)``, or mark a
free view. A square ``(3, 3)`` array at ``N == 3`` reads both ways, so hawk will
not guess: say which with ``layout="samples_first"`` / ``layout="samples_last"``
or a marker. ``layout=`` says which axis holds the samples; it does not make a
copy, so an array that is not a zero-copy view is refused either way.

The framework bridges (``hawk.frameworks.torch``, ``jax``, ``warp``) take
sample-major arrays and copy them to fit the kernel, a copy per call. Each such
copy (a sample-major array made component-major, a non-contiguous array made
contiguous, a float array cast up to the call's precision) issues a
:class:`hawk.errors.LayoutWarning`, a ``UserWarning`` subclass. To make every
copy an error instead, raised before anything is copied:

.. code-block:: python

   import warnings

   import hawk.errors
   warnings.filterwarnings("error", category=hawk.errors.LayoutWarning)

One sample
~~~~~~~~~~

A one-dimensional value given for a ``Vector[3]`` array is one sample: it runs
through the same kernel as a batch of one, and a plan call returns each output
with the batch axis of length 1 (a ``Vector[3]`` output has shape ``(3, 1)``). A
sample given for a ``Mutable`` is bound as an array, written in place; a Python
number for a ``Mutable`` is refused.

The sample count of a ``Grid`` kernel
-------------------------------------

A hawk kernel can declare the shape of its samples, ``sample: Grid["channel", "sample":50]``
(see hawk's *Across lanes*). The plan reads that declaration from the kernel's description
(``launch.sample_space``) when it binds, so the caller gives the sample count in the kernel's own
terms:

.. code-block:: python

   import numpy as np
   import hawk
   from hawk import Grid, Scalar


   @hawk.kernel
   def per_channel(sample: Grid["channel", "sample":50], x: Scalar) -> Scalar:
       return hawk.sum(x * x, over="sample")


   plan = hawk.deploy(per_channel)
   x = np.random.default_rng(1).normal(size=(4, 50))
   print(plan(x=x).shape, plan(x=x, channel=4).shape)

.. code-block:: text

   (4,) (4,)

- The runtime extent is the first axis's label (``channel=4``), or comes from a sample-shaped
  array: ``x`` of shape ``(4, 50)``, or ``(w, 4, 50)`` for a vector array. The array is used as
  a flat view; nothing is copied.
- ``n=`` is refused on such a kernel and names the label to pass instead. An array whose
  static axes differ from the declaration is refused by name.
- Outputs come back sample-shaped. A reduced output (``hawk.sum(..., over=)``) or a
  ``Mutable["bin":256]`` sink is allocated in its own shape and zeroed; one you pass must match
  that shape, and keeps its contents.
- A launch that binds only ``Table`` arrays has no sample count to read, since a table's length is
  never the sample count; it is refused, for every kernel. Pass a per-sample array or the extent.
- An ``Index`` array has the width the kernel declares (``int32`` unless declared ``Index[int64]``). ``bind``
  and ``rebind`` refuse another width by name and say which type to pass; ``run`` converts per call and
  ``hawk.simulate`` once at entry, so nothing is copied at a launch.
- ``Plan.bind`` and ``hawk.until_done`` take sample-shaped arrays the same way. A kernel
  with a ``group`` compacts by group: see :doc:`/content/runners/scan_and_compaction`.


Roadmap
-------

DLPack is spoken by many more frameworks than are certified here.
TensorFlow and Keras reach this layer by the same protocol, but only the
bridges ``hawk.frameworks.BRIDGES`` lists as certified are claimed as
supported; this page makes no claim beyond them.

API
---

:func:`hawk.import_buffer`, :class:`hawk.Requirements` and :class:`hawk.errors.BufferRequirementError` are
described on the :doc:`API reference </content/reference/api-reference>`.
