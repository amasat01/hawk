```{raw} html
<div class="raptor-hero">
  <img class="raptor-reveal dark-light" src="_static/brand/wide_family_hawk.svg" alt="hawk">
</div>
```

# hawk

**One kernel, two machines.** hawk is a Python DSL (domain-specific
language) for writing a numerical kernel once and running it, unchanged,
on CPU or GPU. It is also a language you extend to your own domain: teach it
the objects of your field once, and every kernel speaks them.

```{raw} html
:file: _static/ecosystem/ecosystem_cards_hawk.html
```

**What hawk kernels do on a GPU**

```{raw} html
<figure class="perf-glimpse">
<a href="https://amasat01.github.io/eagle/content/performance.html"><img src="https://raw.githubusercontent.com/amasat01/eagle/main/docs/_static/perf/readme_gpu.svg" alt="Bar chart of wall time per tool for a million RK4 oscillators on one GPU, log scale: hawk.simulate, NVIDIA Warp, JAX, CuPy and PyTorch; the numbers are on eagle's performance page." style="max-width:100%;height:auto"></a>
<figcaption>A million RK4 oscillators, each stopping at its own step, written as one hawk kernel and run by `hawk.simulate`: wall time per tool, log scale. Measured by eagle's committed performance cards. <a href="https://amasat01.github.io/eagle/content/performance.html">Every device, workload and arm</a>.</figcaption>
</figure>
```

A kernel is a plain Python function decorated `@hawk.kernel`. hawk turns
it into a small typed representation of what it computes, derives its
forward- and reverse-mode derivatives from that representation, and
compiles it to run on host or device through `hawk.deploy`.

```{image} _static/capmap.svg
:alt: Capability map, which tool has a documented way to do each block of work, on the CPU and the GPU.
:class: only-light
```

```{image} _static/capmap-dark.svg
:alt: ""
:class: only-dark
```

*Where each tool covers the work.* The [comparison across tools](https://amasat01.github.io/where_raptor_fits.html) has the charts and the numbers behind them.

```python
import hawk
from hawk import Mutable, Param, Scalar

@hawk.kernel
def scale(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b
```

That is the whole authoring surface: each parameter's type says the role
its argument plays for every sample (`Scalar` a per-sample input, `Param` a
uniform constant, `Mutable[...]` an output array; defined in full in the
first tutorial, next), plus an ordinary arithmetic body.
`hawk.build` compiles it for host and device in one call —
`pip install raptor-hawk` (the CPU route; for a GPU add the `[cuda12]` or `[cuda13]` extra, see the
[full install guide](content/installation)) is all it takes to try it.

::::{grid} 2
:gutter: 3

:::{grid-item-card} Start here
:link: content/tutorials/01_your_first_kernel
:link-type: doc
Write, build and run a kernel in about five minutes — then run the same
one on a GPU with the same call.
:::

:::{grid-item-card} Domains
:link: content/domains
:link-type: doc
One worked case per field, from orbits and fluids to finance and
signals, each checked against an answer that does not come from hawk.
:::

:::{grid-item-card} Tutorials
:link: content/tutorials
:link-type: doc
Arguments and shapes, stopping conditions, gradients backward and
forward, lookups and sums.
:::

:::{grid-item-card} Reference
:link: content/reference/api-reference
:link-type: doc
Every public name in `hawk`, `hawk.math`, `hawk.ext`, `hawk.diff`,
`hawk.backends`, `hawk.targets` and `hawk.runtime`.
:::
::::

New to the whole RAPTOR family? The landing page's
[Start here](https://amasat01.github.io/start_here.html) walks through one
kernel, a million samples and a PyTorch fit in ten minutes, across every
repo at once.

## Where hawk sits

hawk is the kernel-authoring layer of the RAPTOR family. It writes and
compiles kernels, and `hawk.deploy` builds a kernel into a plan that runs on the host
or the device, wherever the arrays live, over the protocol [raptor](https://amasat01.github.io/raptor/)
defines and [aether](https://amasat01.github.io/aether/) provides the
vector-algebra vocabulary for.

```text
hawk (kernel authoring)  --->  backend libraries (compile and run)  --->  eagle (execution) and aether (numerics core)
```

hawk authors the kernels. A backend is a compiled library, one per kind of
machine, that compiles the kernels and runs them; hawk talks to it through
the contracts raptor defines. aether lays out arrays and provides the
device-safe vector-algebra vocabulary; eagle launches and captures what
runs on top of it. raptor is the dependency-free foundation that defines
the manifest and protocol contracts hawk and eagle both build to without
depending on each other.

```{toctree}
:caption: Start here
:maxdepth: 1
:hidden:

content/installation
content/quickstart
content/coming_from_jax
content/coming_from_pytorch
content/coming_from_numpy
content/coming_from_warp
content/migration
```

```{toctree}
:caption: Tutorials
:maxdepth: 1
:hidden:

content/tutorials
```

```{toctree}
:caption: Examples
:maxdepth: 1
:hidden:

content/examples
```

```{toctree}
:caption: Graphs, runners and frameworks
:maxdepth: 1
:hidden:

content/graphs/index
content/runners/index
content/multi_kernel/index
content/bridges/index
content/performance
```

```{toctree}
:caption: How-to guides
:maxdepth: 1
:hidden:

content/howto_results
content/howto_streams
content/howto_gemm
content/howto_fft
content/howto_threading
content/howto_several_devices
content/howto_build_cache
content/howto_describe_a_build
content/howto_precision_settings_options
content/howto_host_compiler
content/howto_read_a_kernel_ir
content/howto_cpp_kernels
content/determinism
```

```{toctree}
:caption: Domains
:maxdepth: 1
:hidden:

content/domains
```

```{toctree}
:caption: Explanation
:maxdepth: 1
:hidden:

content/explanation
```

```{toctree}
:caption: Reference
:maxdepth: 1
:hidden:

content/reference/api-reference
content/reference/errors-and-refusals
content/reference/environment-variables
content/reference/command-line
content/broadcasting
content/derivatives
content/concepts/derivatives
content/linear_algebra
content/emit_form
content/embedded
content/glossary
```

```{toctree}
:caption: Contributing
:maxdepth: 1
:hidden:

content/contributing
content/upgrading-and-contributing/contributing-to-hawk
```
