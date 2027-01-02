# Workloads


A large class of scientific code integrates many independent problems at
once: one trajectory, one particle or one parameter sample per GPU thread,
each with its own state, its own control flow and its own stopping point.
Written for the GPU, this class tends to lose efficiency in four places:

- **launch overhead**, when every step is a separate kernel launch from the
  host;
- **host round trips**, when the host has to read a device value every step
  to decide whether to continue;
- **finished samples**, when samples that have stopped keep occupying the
  batch and keep being computed;
- **idle samples**, when a launch is too small to fill the device.

The benchmark is built to exercise all four. It integrates a batch of damped
harmonic oscillators, each with its own frequency, damping ratio and initial
state, using a fixed-step classical Runge-Kutta (RK4) scheme. Each sample
stops after its **own** number of steps. In the *spread* configurations those
step counts are drawn log-uniformly over two decades, so most of the batch
finishes early; in the *uniform* configuration every sample runs the full
count, a dense, all-active batch. The batch size N runs from 10³ to 10⁶.

The step is written once, as a hawk kernel, one sample at a time:

```python
@hawk.kernel
def rkf78_attempt(t_final: Param, terminated: Terminated, s: Mutable[Vector[6]],
                  t: Mutable[Scalar], h: Mutable[Scalar],
                  n_acc: Mutable[UInt32], n_rej: Mutable[UInt32]):
    # One adaptive RKF7(8) attempt of this sample, with its step-size controller.
    s0 = s
    t0 = t
    last = h >= t_final - t0
    step = m.where(last, t_final - t0, h)  # clip onto the final time
    s8, err = rkf78_stages(s0, step, m.sqrt)
    ratio = error_ratio(s0, s8, err, abs, m.fmax)
    accept = ratio < 1.0
    expo = m.where(accept, EXP_ACCEPT, EXP_REJECT)
    h = step * m.fmin(MAX_SCALE, m.fmax(MIN_SCALE, SAFETY * ratio ** expo))
    s = m.where(accept, m.vec(s8), s0)
    t1 = m.where(accept, m.where(last, t_final, t0 + step), t0)
    t = t1
    n_acc = n_acc + m.uint32(m.where(accept, 1.0, 0.0))
    n_rej = n_rej + m.uint32(m.where(accept, 0.0, 1.0))
    terminated = t1 >= t_final  # the sample finishes itself
```

`terminated: Terminated` is the per-sample stop mask: a finished sample keeps
its state. `x`, `v` and `k` are read as plain variables holding last launch's
value and reassigned to the next one, which is what updates the state in
place, launch after launch.


## The ways of running it

All arms do the same arithmetic in the same precision (float64) on the same
samples, on the same device; the card's arm table lists each one's loop
structure, and the card records every arm's code.

**hawk + hawk.** The kernel is built with {func}`hawk.deploy` and run until every
sample has finished with {func}`hawk.until_done`: the step, which finishes
its own samples, is captured once as the body of a `while` of a graph,
one CUDA graph whose WHILE node repeats it until the finished count reaches
N. One graph launch runs the whole integration; the host does not read
anything until it is done.

```python
st.runner = hawk.until_done(hawk.deploy(rkf78_attempt, precision=SCALAR), max_steps=MAX_ATTEMPTS,
                             t_final=T_FINAL, terminated=st.terminated,
                             **st.arrays, **options)
```

The plain `@hawk.kernel` decorator builds the automatic kernel. By default
{func}`hawk.until_done` auto-routes it past this device-loop/"band" shape
for most batch sizes: a batch of at most a quarter of what one fused wave holds
takes one fused launch of the whole run, and one of at least eight times the
threads the persistent (work-stealing) launch keeps resident takes the
persistent launch -- both no-graph, no-map, one host-device sync total; in
between, the runner times both entries and keeps the faster. The band shown
above (each launch running as many steps per sample as the policy picks, 8
to 64, with the state in registers) is still reachable, and is what this
row forces explicitly so its loop-structure description, byte model and
kernel count stay meaningful; it is also what any artifact falls back to
when a reorder is requested, or when the fast entries are unavailable. The
other hawk + hawk arms vary one thing at a time:

- **compaction**: the single step traced under a kind whose guard reads an
  active-set index map (hawk `Guard(active_set=True)`); every 16 steps, when
  a sample finished since the last time, an {class}`hawk.ActiveSet`
  recomputes the map on the device, inside the same graph, so the launch
  covers only the samples still running;
- **compaction + reorder**: the same loop, plus an occasional physical
  reorder of every per-sample array once the live samples spread thin over
  their warps (`hawk.ActiveSet(mask, reorder=theta)`), restored to sample
  order at the end;
- **K fused steps per launch**: `@hawk.kernel(steps=16)`, with and without
  compaction (every 64 steps);
- **hawk auto (hawk picks the launch mode)**:
  `@hawk.kernel(steps="auto")` on the active-set kind -- this row is the one
  left on `hawk.until_done`'s own default pick, so it takes the fast,
  no-graph launch described above (fused or persistent, by the size rule) and the band
  (compacting between launches) only when those entries are unavailable or a reorder is requested;
  the card records which one each run actually took;
- **hawk + hawk persistent**: the plain automatic kernel forced through
  hawk's persist entry -- one launch, no graph, no map, no policy kernel, a
  grid sized from the SM count in which each sample takes the next unfinished
  sample off a counter whenever its own finishes;
- **hawk.simulate**: the same automatic kernel run by {func}`hawk.simulate`
  (its bound form, `hawk.until_done`, so the repetitions reuse one build),
  given its state and parameters by name -- it auto-routes the same way;
- **eager launch loop**: the single step (`.step`, one step per launch)
  launched from a Python loop with a host read of the finished count after
  every step: the most direct loop, every intermediate state one host read
  away.

```python
    st.runner = hawk.until_done(hawk.deploy(rkf78_attempt, precision=SCALAR), t_final=T_FINAL,
                                max_steps=MAX_ATTEMPTS, **st.arrays)
```

**CuPy and PyTorch, masked.** The same arithmetic as array expressions over
the whole batch, with `where` keeping finished samples unchanged and a host
check that some sample is still running after every step; PyTorch also runs
with a block of 16 steps captured as a CUDA graph and replayed. This is how
the computation is commonly written in an array framework: no kernel to
write, and elementwise kernels that stream memory efficiently. Finished
samples are still computed and then discarded.

**JAX and Warp.** JAX compiles a per-sample `lax.while_loop`, batched with
`vmap`, into one executable; Warp runs an explicit per-thread kernel, one
thread per sample, each stopping at its own step.

**CPU OpenMP.** The same hawk kernel: its arrays on the host select the host
side of the same `hawk.deploy`, run by hawk + hawk's OpenMP host team on at most
8 threads. It needs no device and no transfers, and it is the correctness
reference the other arms are checked against.
