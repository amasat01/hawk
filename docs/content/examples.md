# How-to guides

Standalone pages, one task each. Start wherever the task matches what you need.

## Write kernels

Every way to write and call a kernel, reusing one kernel family, and what to do when hawk cannot spell a construct.

```{toctree}
:maxdepth: 1

examples/06_every_form_of_a_kernel
examples/03_kernelkind_reuse
vocabulary/when_hawk_cant_spell_it
examples/01_ensemble_drag_throughput
examples/05_embedded_c_target
```

## Derivatives

Check a gradient, compare it with torch, and mix analytic physics with a learned correction. The names and options are on the [derivatives reference](derivatives).

```{toctree}
:maxdepth: 1

examples/02_autodiff_finite_difference_check
examples/autodiff_vs_torch
examples/two_body_hybrid
```

## Linear algebra

Solve, factor and decompose a small matrix in every sample.

```{toctree}
:maxdepth: 1

howto_linear_algebra
```

## Sparse samples

Run a list of samples you built, and loops whose length is known at run time.

```{toctree}
:maxdepth: 1

howto_index_set
```

## Random draws

Counter-based uniform, normal, lognormal, exponential, Bernoulli, integer, Poisson and correlated draws, the same on every run.

```{toctree}
:maxdepth: 1

howto_random_draws
```

## Rays and meshes

Test a ray against a sphere, a box or a triangle, and find the nearest hit in a mesh.

```{toctree}
:maxdepth: 1

howto_rays_and_meshes
```

## Your own Python step

Run a Python function inside a graph, give it a gradient, and run a stepping loop to the end.

```{toctree}
:maxdepth: 1

howto_host_step
howto_graph_composer
howto_whole_plane
howto_run_loop
howto_hand_made_map
howto_busy
```

## Wide values

Vectors with hundreds of components, and wide input and output arrays.

```{toctree}
:maxdepth: 1

howto_wide_values
best_practices
```

