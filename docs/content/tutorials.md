# Tutorials

Short notebooks that build on each other: read them in the order of their numbers, from first use to advanced. New words are in the [glossary](glossary).

## The language

Write, build and run a kernel; pick the array types; stop a sample when it is done; take gradients backward and forward; read a table, scatter into bins and sum across a batch; go through branches and stops; choose a dispatch strategy; reach neighbouring samples.

```{toctree}
:maxdepth: 1

tutorials/01_your_first_kernel
tutorials/02_arguments_and_shapes
tutorials/03_stop_when_youre_done
tutorials/04_gradients_backward
tutorials/05_gradients_forward
tutorials/06_lookups_scatters_and_sums
tutorials/07_gradients_through_branches_and_stops
tutorials/08_choosing_a_dispatch_strategy
tutorials/09_per_sample_control
```

## Your own vocabulary

Declare the objects of your field once and every kernel speaks them, with a derivative you supply yourself and tapes of a stepping kernel.

```{toctree}
:maxdepth: 1

vocabulary
vocabulary/01_a_family_of_kernels
vocabulary/02_extend_by_inheritance
vocabulary/03_your_own_derivative
vocabulary/04_capstone
vocabulary/05_tapes_and_events
```

Next: the [Domains](domains) pages, one worked case per field.
